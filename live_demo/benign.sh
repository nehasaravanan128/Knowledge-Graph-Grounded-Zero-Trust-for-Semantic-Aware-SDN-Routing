#!/usr/bin/env bash
# Everyday traffic for one demo host. Logs every request: "<epoch> <service> ok|fail"
#   bash benign.sh <role> <logfile>        role: office | admin | iot | customer | partner
ROLE=$1; LOG=$2
WEB=192.168.3.10; WEB2=192.168.3.11; MAIL=192.168.3.25; DB=192.168.20.50
SSH=192.168.20.60; DNS=192.168.20.2; FILES=192.168.20.80; PRINTER=192.168.20.90

rec() { echo "$(date +%s.%N | cut -c1-14) $1 $2" >> "$LOG"; }
web() { code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://$1/$2"); [ "$code" = 200 ] && rec web ok || rec web fail; }
tcp() { (echo "$3"; sleep "${4:-0.3}") | nc -w 3 "$1" "$2" | grep -q . && rec "$5" ok || rec "$5" fail; }
dns() { dig +short +time=2 +tries=1 @"$DNS" "$1" >/dev/null && rec dns ok || rec dns fail; }

sleep "$(( RANDOM % 5 )).$(( RANDOM % 10 ))"          # users don't all start at once
while true; do
  r=$(( RANDOM % 100 ))
  case $ROLE in
    office)
      if   [ $r -lt 45 ]; then dns intranet.local; web $WEB
      elif [ $r -lt 60 ]; then web $WEB2 big.bin
      elif [ $r -lt 72 ]; then tcp $FILES 445 "OPEN share/report.xlsx" 0.5 file
      elif [ $r -lt 82 ]; then tcp $MAIL 25 "HELO pc" 0.3 mail
      elif [ $r -lt 92 ]; then tcp $DB 3306 "SELECT * FROM orders" 0.3 db
      else tcp $PRINTER 9100 "PRINTJOB" 1 print; fi
      sleep "$(( 1 + RANDOM % 3 )).$(( RANDOM % 10 ))" ;;
    admin)
      if   [ $r -lt 30 ]; then tcp $SSH 22 "uptime" "$(( 1 + RANDOM % 4 ))" ssh
      elif [ $r -lt 50 ]; then tcp $DB 3306 "SHOW PROCESSLIST" 0.5 db
      elif [ $r -lt 60 ]; then tcp $FILES 445 "BACKUP" 2 file
      else dns intranet.local; web $WEB; fi
      sleep "$(( 1 + RANDOM % 3 )).$(( RANDOM % 10 ))" ;;
    iot)   # the printer reports status to the file server now and then
      tcp $FILES 445 "STATUS toner=low" 0.2 file; sleep $(( 5 + RANDOM % 5 )) ;;
    customer)
      if [ $r -lt 70 ]; then web $WEB; else web $WEB2 big.bin; fi
      sleep "$(( RANDOM % 3 )).$(( RANDOM % 10 ))" ;;
    partner)
      if [ $r -lt 60 ]; then tcp $MAIL 25 "HELO partner" 0.3 mail; else web $WEB; fi
      sleep "$(( 1 + RANDOM % 4 ))" ;;
  esac
done
