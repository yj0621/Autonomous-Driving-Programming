#!/usr/bin/env bash
# Self-contained installer: a compressed Git-checkout payload is appended.
set -euo pipefail
if [ "$(id -u)" != 0 ]; then
  echo "Run inside the supplied container as container root (sudo bash $0)." >&2
  exit 1
fi
ROOT=/home/misys
REPO=$ROOT/frenet_mlp_source
STACK=$ROOT/forza_ws/race_stack
EXP=$REPO/experiments/frenet_mlp_20261207
if [ ! -f "$STACK/install/setup.bash" ] || [ ! -d "$STACK/base_system/f110_simulator" ]; then
  echo "The supplied misys:forza_full race stack is required." >&2
  exit 1
fi
if [ -e "$REPO" ]; then
  echo "Refusing to overwrite $REPO; use a fresh base container." >&2
  exit 1
fi
LINE=$(LC_ALL=C awk '/^__FRENET_ARCHIVE_PAYLOAD__$/ {print NR+1; exit}' "$0")
[ -n "$LINE" ] || { echo "Missing source payload." >&2; exit 1; }
ACTUAL=$(tail -n +"$LINE" "$0" | sha256sum | awk '{print $1}')
[ "$ACTUAL" = "__PAYLOAD_SHA256__" ] || { echo "Source payload checksum mismatch." >&2; exit 1; }
mkdir "$REPO"
tail -n +"$LINE" "$0" | tar --no-same-owner -xz -C "$REPO"
test -d "$REPO/.git"
MODEL=$EXP/project/team_materials/tln_first_run/experiments/tln_fresh/revision_dynamic_v5/frenet_mlp_weights.npz
echo "4bf7aed332a019c7b9c9eaa64039cb38a0fd20925edd719dd7a57a2095280e9f  $MODEL" | sha256sum -c
# Berlin map is a permitted asset. Do not alter existing installed packages.
for dest in "$STACK/stack_master/maps/berlin" "$STACK/install/stack_master/share/stack_master/maps/berlin"; do
  if [ -d "$dest" ]; then
    for f in berlin.png berlin.yaml global_waypoints.json; do
      cmp "$EXP/project/maps/berlin/$f" "$dest/$f" || { echo "Existing Berlin map differs: $dest/$f" >&2; exit 1; }
    done
  else
    mkdir -p "$dest"
    cp -a "$EXP/project/maps/berlin/." "$dest/"
    chown -R misys:misys "$dest"
  fi
done
# The dated instructor patch is a supplied package update, not our internal code.
bash "$EXP/submission/apply_instructor_settings.sh" "$STACK" "$EXP/submission/instructor_settings/final_setting.tar.gz"
cp "$EXP/submission/README.md" "$ROOT/README.md"
git -C "$REPO" log --stat > "$ROOT/git_commit_history.txt"
cat > "$ROOT/run_final_demo.sh" <<'RUNNER'
#!/usr/bin/env bash
set -e
exec bash /home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/submission/run_final_demo.sh "$@"
RUNNER
chmod 755 "$ROOT/run_final_demo.sh"
if [ "$(readlink -f "$0")" != "$ROOT/install_final_demo.sh" ]; then
  cp "$0" "$ROOT/install_final_demo.sh"
fi
chmod 755 "$ROOT/install_final_demo.sh"
chown misys:misys "$ROOT/install_final_demo.sh"
chown -R misys:misys "$REPO"
chown misys:misys "$ROOT/README.md" "$ROOT/git_commit_history.txt" "$ROOT/run_final_demo.sh"
# Verify user-site packages as the original image user; installation uses no network.
su -s /bin/bash misys -c 'source /opt/ros/humble/setup.bash && source /home/misys/forza_ws/race_stack/install/setup.bash && python3 -c "import numpy, scipy, numba, rclpy, race_manager.track, race_manager.placement, f1tenth_gym_ros"'
echo "Frenet MLP installed. Read /home/misys/README.md."
exit 0
__FRENET_ARCHIVE_PAYLOAD__
