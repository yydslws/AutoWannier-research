#!/bin/bash
while rows=$(ps -s "$1" -o pid=,rss=,comm=) && [[ -n $rows ]]; do
 awk -v t="$(date -Is)" '{print t,$1,$2,$3}' <<< "$rows"
 sleep 60
done
