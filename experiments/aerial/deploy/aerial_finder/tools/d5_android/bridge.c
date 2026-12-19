#define _GNU_SOURCE
/* Forward D5 control between the dog's internal ethernet and its Wi-Fi.
 * Runs on the Android board: eth0 talks to the Orin, wlan0 talks to the Mac.
 * Samples are copied through and are not parsed here. The Mac service decodes them.
 * Nothing is written until the other side sends one.
 */

#include "stream.h"

#include <dds/dds.h>

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#define N_TO 9
#define N_FROM 9
#define MAX_PAYLOAD (256 * 1024)

typedef struct {
    const char *name;
    int reliable;
} topic_spec;

static const topic_spec TO_ROBOT[N_TO] = {
    {"d5w_battery_query_request", 1},
    {"d5w_locomotion_command_request", 1},
    {"d5w_locomotion_gear_query_request", 1},
    {"d5w_locomotion_status_query_request", 1},
    {"d5w_locomotion_style_query_request", 1},
    {"d5w_locomotion_speed", 0},
    {"d5w_locomotion_posture", 0},
    {"d5w_locomotion_gear_setting", 0},
    {"d5w_locomotion_style_setting", 0},
};

static const topic_spec FROM_ROBOT[N_FROM] = {
    {"d5w_battery_query_response", 1},
    {"d5w_locomotion_command_response", 1},
    {"d5w_locomotion_gear_query_response", 1},
    {"d5w_locomotion_status_query_response", 1},
    {"d5w_locomotion_style_query_response", 1},
    {"d5w_imu_data", 0},
    {"d5w_localization_data", 0},
    {"d5w_localization_status", 0},
    {"d5w_navigation_status", 0},
};

typedef struct {
    const char *role;
    const char *name;
} label_t;

static volatile sig_atomic_t g_stop;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static void on_pub_matched(dds_entity_t writer, const dds_publication_matched_status_t status, void *arg) {
    label_t *label = arg;
    (void)writer;
    fprintf(stderr, "%s %s pub_matched %d\n", label->role, label->name, status.current_count);
    fflush(stderr);
}

static void on_sub_matched(dds_entity_t reader, const dds_subscription_matched_status_t status, void *arg) {
    label_t *label = arg;
    (void)reader;
    fprintf(stderr, "%s %s sub_matched %d\n", label->role, label->name, status.current_count);
    fflush(stderr);
}

static dds_qos_t *make_qos(int reliable) {
    dds_qos_t *qos = dds_create_qos();
    dds_data_representation_id_t reps[2] = {
        DDS_DATA_REPRESENTATION_XCDR1,
        DDS_DATA_REPRESENTATION_XCDR2,
    };
    if (reliable) {
        dds_qset_reliability(qos, DDS_RELIABILITY_RELIABLE, DDS_SECS(10));
        dds_qset_durability(qos, DDS_DURABILITY_TRANSIENT_LOCAL);
        dds_qset_history(qos, DDS_HISTORY_KEEP_LAST, 5);
    } else {
        dds_qset_reliability(qos, DDS_RELIABILITY_BEST_EFFORT, 0);
        dds_qset_durability(qos, DDS_DURABILITY_VOLATILE);
        dds_qset_history(qos, DDS_HISTORY_KEEP_LAST, 1);
    }
    dds_qset_data_representation(qos, 2, reps);
    return qos;
}

static char *domain_xml(const char *iface, const char *peer, int multicast, int index, const char *log_name) {
    char *xml = NULL;
    int n = asprintf(
        &xml,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
        "<CycloneDDS xmlns=\"https://cdds.io/config\">"
        "<Domain Id=\"any\">"
        "<General>"
        "<Transport>udp</Transport>"
        "<AllowMulticast>%s</AllowMulticast>"
        "<Interfaces><NetworkInterface name=\"%s\" prefer_multicast=\"false\" presence_required=\"true\"/></Interfaces>"
        "<EnableMulticastLoopback>true</EnableMulticastLoopback>"
        "</General>"
        "<Discovery>"
        "<Tag>PUDU_INTERNAL</Tag>"
        "<ParticipantIndex>%d</ParticipantIndex>"
        "<MaxAutoParticipantIndex>30</MaxAutoParticipantIndex>"
        "<Peers><Peer Address=\"%s\"/></Peers>"
        "</Discovery>"
        "<Tracing><Verbosity>config</Verbosity><OutputFile>/data/local/tmp/dds-%s.log</OutputFile></Tracing>"
        "</Domain></CycloneDDS>",
        multicast ? "true" : "false",
        iface,
        index,
        peer,
        log_name);
    if (n < 0) {
        return NULL;
    }
    return xml;
}

static int write_full(int fd, const void *buf, size_t n) {
    const uint8_t *p = buf;
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

static int read_full(int fd, void *buf, size_t n) {
    uint8_t *p = buf;
    while (n) {
        ssize_t r = read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (r == 0) {
            return -1;
        }
        p += (size_t)r;
        n -= (size_t)r;
    }
    return 0;
}

static int send_frame(int fd, uint8_t topic, const uint8_t *payload, uint32_t len) {
    uint8_t head[5];
    head[0] = topic;
    memcpy(head + 1, &len, 4);
    if (write_full(fd, head, 5) < 0) {
        return -1;
    }
    return write_full(fd, payload, len);
}

static int recv_frame(int fd, uint8_t *topic, uint8_t **payload, uint32_t *len) {
    uint8_t head[5];
    if (read_full(fd, head, 5) < 0) {
        return -1;
    }
    *topic = head[0];
    memcpy(len, head + 1, 4);
    if (*len > MAX_PAYLOAD) {
        fprintf(stderr, "frame too large %u\n", *len);
        return -1;
    }
    *payload = malloc(*len ? *len : 1);
    if (*payload == NULL) {
        return -1;
    }
    if (*len && read_full(fd, *payload, *len) < 0) {
        free(*payload);
        return -1;
    }
    return 0;
}

static const topic_spec *spec_by_index(uint8_t index) {
    if (index < N_TO) {
        return &TO_ROBOT[index];
    }
    if (index < N_TO + N_FROM) {
        return &FROM_ROBOT[index - N_TO];
    }
    return NULL;
}

static int run_side(const char *role, dds_domainid_t domain_id, const char *xml, int link, int write_to_robot) {
    const topic_spec *write_topics = write_to_robot ? TO_ROBOT : FROM_ROBOT;
    const topic_spec *read_topics = write_to_robot ? FROM_ROBOT : TO_ROBOT;
    int n_write = write_to_robot ? N_TO : N_FROM;
    int n_read = write_to_robot ? N_FROM : N_TO;
    uint8_t write_base = write_to_robot ? 0 : N_TO;
    uint8_t read_base = write_to_robot ? N_TO : 0;
    dds_entity_t writers[N_TO > N_FROM ? N_TO : N_FROM];
    dds_entity_t readers[N_TO > N_FROM ? N_TO : N_FROM];
    unsigned counts[N_TO + N_FROM];
    int i;

    memset(counts, 0, sizeof counts);
    if (dds_create_domain(domain_id, xml) < 0) {
        fprintf(stderr, "%s dds_create_domain failed\n", role);
        return 1;
    }
    dds_entity_t participant = dds_create_participant(domain_id, NULL, NULL);
    if (participant < 0) {
        fprintf(stderr, "%s dds_create_participant failed %d\n", role, (int)participant);
        return 1;
    }
    for (i = 0; i < n_write; i++) {
        label_t *label = calloc(1, sizeof *label);
        dds_qos_t *qos = make_qos(write_topics[i].reliable);
        dds_listener_t *listener = dds_create_listener(label);
        label->role = role;
        label->name = write_topics[i].name;
        dds_lset_publication_matched(listener, on_pub_matched);
        dds_entity_t topic = dds_create_topic(participant, &AMAFOS_Stream_desc, write_topics[i].name, NULL, NULL);
        writers[i] = dds_create_writer(participant, topic, qos, listener);
        dds_delete_qos(qos);
        if (topic < 0 || writers[i] < 0) {
            fprintf(stderr, "%s writer %s failed\n", role, write_topics[i].name);
            return 1;
        }
    }
    for (i = 0; i < n_read; i++) {
        label_t *label = calloc(1, sizeof *label);
        dds_qos_t *qos = make_qos(read_topics[i].reliable);
        dds_listener_t *listener = dds_create_listener(label);
        label->role = role;
        label->name = read_topics[i].name;
        dds_lset_subscription_matched(listener, on_sub_matched);
        dds_entity_t topic = dds_create_topic(participant, &AMAFOS_Stream_desc, read_topics[i].name, NULL, NULL);
        readers[i] = dds_create_reader(participant, topic, qos, listener);
        dds_delete_qos(qos);
        if (topic < 0 || readers[i] < 0) {
            fprintf(stderr, "%s reader %s failed\n", role, read_topics[i].name);
            return 1;
        }
    }
    fprintf(stderr, "%s ready writers=%d readers=%d\n", role, n_write, n_read);
    fflush(stderr);

    int flags = fcntl(link, F_GETFL, 0);
    fcntl(link, F_SETFL, flags | O_NONBLOCK);

    while (!g_stop) {
        uint8_t topic_index;
        uint8_t *payload = NULL;
        uint32_t len = 0;
        for (;;) {
            ssize_t peeked = recv(link, &topic_index, 1, MSG_PEEK | MSG_DONTWAIT);
            if (peeked < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                if (errno == EINTR) {
                    continue;
                }
                fprintf(stderr, "%s link read failed\n", role);
                return 1;
            }
            if (peeked == 0) {
                fprintf(stderr, "%s link closed\n", role);
                return 1;
            }
            fcntl(link, F_SETFL, flags);
            if (recv_frame(link, &topic_index, &payload, &len) < 0) {
                fprintf(stderr, "%s frame failed\n", role);
                return 1;
            }
            fcntl(link, F_SETFL, flags | O_NONBLOCK);
            const topic_spec *spec = spec_by_index(topic_index);
            int local = (int)topic_index - (int)write_base;
            if (spec != NULL && local >= 0 && local < n_write) {
                AMAFOS_Stream sample;
                memset(&sample, 0, sizeof sample);
                sample.m_data._buffer = payload;
                sample.m_data._length = len;
                sample.m_data._maximum = len;
                sample.m_data._release = false;
                dds_return_t wr = dds_write(writers[local], &sample);
                if (wr < 0) {
                    fprintf(stderr, "%s write %s failed %d\n", role, spec->name, (int)wr);
                } else {
                    fprintf(stderr, "%s wrote %s %uB\n", role, spec->name, len);
                }
            }
            free(payload);
            fflush(stderr);
        }

        for (i = 0; i < n_read; i++) {
            AMAFOS_Stream sample;
            void *ptrs[1] = {&sample};
            dds_sample_info_t info;
            memset(&sample, 0, sizeof sample);
            dds_return_t n = dds_take(readers[i], ptrs, &info, 1, 1);
            if (n < 0) {
                fprintf(stderr, "%s take failed %d\n", role, (int)n);
                return 1;
            }
            if (n == 0 || !info.valid_data) {
                if (n > 0) {
                    AMAFOS_Stream_free(&sample, DDS_FREE_CONTENTS);
                }
                continue;
            }
            uint32_t nbytes = sample.m_data._length;
            uint8_t index = (uint8_t)(read_base + i);
            fcntl(link, F_SETFL, flags);
            int sent = send_frame(link, index, sample.m_data._buffer, nbytes);
            fcntl(link, F_SETFL, flags | O_NONBLOCK);
            counts[index] += 1;
            if (counts[index] == 1 || counts[index] % 100 == 0) {
                fprintf(stderr, "%s forward %s n=%u %uB\n", role, read_topics[i].name, counts[index], nbytes);
                fflush(stderr);
            }
            AMAFOS_Stream_free(&sample, DDS_FREE_CONTENTS);
            if (sent < 0) {
                fprintf(stderr, "%s forward send failed\n", role);
                return 1;
            }
        }
        usleep(20000);
    }
    return 0;
}

static int start_worker(const char *role, dds_domainid_t domain, const char *xml, int link, int other, int write_to_robot) {
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return -1;
    }
    if (pid == 0) {
        close(other);
        signal(SIGTERM, on_signal);
        signal(SIGINT, on_signal);
        int rc = run_side(role, domain, xml, link, write_to_robot);
        _exit(rc);
    }
    return pid;
}

int main(int argc, char **argv) {
    const char *wire_iface = "eth0";
    const char *wifi_iface = "wlan0";
    const char *wire_peer = "10.254.254.1";
    const char *wifi_peer = "192.168.2.37";
    const char *log_path = NULL;
    int daemonize = 0;
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--daemon") == 0) {
            daemonize = 1;
        } else if (strcmp(argv[i], "--log") == 0 && i + 1 < argc) {
            log_path = argv[++i];
        } else if (strcmp(argv[i], "--wifi-peer") == 0 && i + 1 < argc) {
            wifi_peer = argv[++i];
        } else if (strcmp(argv[i], "--wire-peer") == 0 && i + 1 < argc) {
            wire_peer = argv[++i];
        } else if (strcmp(argv[i], "--wire-iface") == 0 && i + 1 < argc) {
            wire_iface = argv[++i];
        } else if (strcmp(argv[i], "--wifi-iface") == 0 && i + 1 < argc) {
            wifi_iface = argv[++i];
        } else {
            fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }

    if (daemonize) {
        pid_t pid = fork();
        if (pid < 0) {
            perror("fork");
            return 1;
        }
        if (pid > 0) {
            return 0;
        }
        if (setsid() < 0) {
            perror("setsid");
            return 1;
        }
        pid = fork();
        if (pid < 0) {
            perror("fork");
            return 1;
        }
        if (pid > 0) {
            return 0;
        }
    }
    if (log_path != NULL) {
        if (freopen(log_path, "w", stderr) == NULL) {
            return 1;
        }
    }
    {
        FILE *pidf = fopen("/data/local/tmp/d5_android_bridge.pid", "w");
        if (pidf != NULL) {
            fprintf(pidf, "%d\n", (int)getpid());
            fclose(pidf);
        }
    }
    setvbuf(stderr, NULL, _IOLBF, 0);

    char *wire_xml = domain_xml(wire_iface, wire_peer, 0, 0, "wire");
    char *wifi_xml = domain_xml(wifi_iface, wifi_peer, 1, 5, "wifi");
    if (wire_xml == NULL || wifi_xml == NULL) {
        fprintf(stderr, "xml alloc failed\n");
        return 1;
    }
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) < 0) {
        perror("socketpair");
        return 1;
    }
    fprintf(stderr, "android bridge wire=%s peer=%s domain=101 wifi=%s peer=%s domain=102\n",
            wire_iface, wire_peer, wifi_iface, wifi_peer);

    pid_t wire_pid = start_worker("wire", 101, wire_xml, sv[0], sv[1], 1);
    pid_t wifi_pid = start_worker("wifi", 102, wifi_xml, sv[1], sv[0], 0);
    close(sv[0]);
    close(sv[1]);
    free(wire_xml);
    free(wifi_xml);
    if (wire_pid < 0 || wifi_pid < 0) {
        return 1;
    }

    int status = 0;
    pid_t done = wait(&status);
    fprintf(stderr, "side %d exited status %d\n", (int)done, status);
    kill(wire_pid, SIGTERM);
    kill(wifi_pid, SIGTERM);
    waitpid(wire_pid, NULL, 0);
    waitpid(wifi_pid, NULL, 0);
    return status == 0 ? 0 : 1;
}
