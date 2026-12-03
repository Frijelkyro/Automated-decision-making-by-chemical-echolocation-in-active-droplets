find -L output/ -mindepth 4 -maxdepth 4 -name exit_times.txt -printf '%h\n' | sed 's|^output/||' | sort > /tmp/finished.txt
