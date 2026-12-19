#!/system/bin/sh
# Copy the Orin camera socket onto Wi-Fi. The Mac asks for TCP-interleaved RTSP.
# toybox nc on this board rejects -L, so accept one client at a time and listen again.
WIFI_IP="${WIFI_IP:-192.168.2.38}"
PORT="${PORT:-8555}"
while true; do
  toybox nc -4 -l -s "$WIFI_IP" -p "$PORT" toybox nc 10.254.254.1 8554
  sleep 0.2
done
