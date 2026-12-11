#!/usr/bin/env bash
# Install only the instructor-supplied bytes; never patch or generate simulator/scorer code.
set -euo pipefail
STACK="$1"
ARCHIVE="$2"
echo "261cfdabd44afb909d8901828b94cf36db66651fb43f18a10dcc7fda30ac342a  $ARCHIVE" | sha256sum -c
apply_exact() {
  local rel="$1" installed="$2" source="$STACK/$1" target="$STACK/$2"
  [[ -f "$source" && -f "$target" ]] || { echo "Missing provided package file: $source or $target" >&2; return 1; }
  tar -xOzf "$ARCHIVE" "$rel" > "$source"
  # Install the same upstream bytes in the already-built ROS package in the base.
  # A symlink installation may already resolve to the source.
  if [[ "$(readlink -f "$source")" != "$(readlink -f "$target")" ]]; then
    cat "$source" > "$target"
  fi
  cmp "$source" "$target"
  local expected
  expected=$(tar -xOzf "$ARCHIVE" "$rel" | sha256sum | awk '{print $1}')
  echo "$expected  $source" | sha256sum -c
  echo "$expected  $target" | sha256sum -c
}
apply_exact stack_master/config/SIM/sim.yaml install/stack_master/share/stack_master/config/SIM/sim.yaml
apply_exact utilities/nodes/race_manager/config/race_manager_params.yaml install/race_manager/share/race_manager/config/race_manager_params.yaml
for name in obstacle_spawner report scorer; do
  apply_exact "utilities/nodes/race_manager/race_manager/$name.py" "install/race_manager/lib/python3.10/site-packages/race_manager/$name.py"
done
echo "Instructor release installed byte-for-byte."
