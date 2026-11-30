source ~/trackmania1/code/tmnf_windows_host.env
cd ~/trackmania1/code/external/TMNF-C
s=$(date +%s.%N); netstat.exe -an -p TCP > /dev/null; e=$(date +%s.%N); echo "netstat.exe: $(echo "$e - $s" | bc) s"
s=$(date +%s.%N); tasklist.exe /FI "IMAGENAME eq TmForever.exe" /NH > /dev/null; e=$(date +%s.%N); echo "tasklist.exe: $(echo "$e - $s" | bc) s"
T0=$(date +%s.%N)
oracle/launch_game.sh 8478 A01-Race > build/smoke/launch2.log 2>&1 &
L=$!
until netstat.exe -an -p TCP | grep -q "127.0.0.1:8478 .*LISTENING"; do sleep 0.5; done
echo "port up after $(echo "$(date +%s.%N) - $T0" | bc) s"
taskkill.exe /IM TmForever.exe /F > /dev/null 2>&1; wait $L; echo "launcher exit $?"
