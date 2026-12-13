#!/bin/bash
# Install (and start) the LaunchAgent that runs the multi-policy queue from
# the frozen run worktree. Usage:
#   RUN_ROOT=../tinyML-final-project-run bash scripts/jobs/install_multipolicy_launchagent.sh [--no-load]
# Uninstall: launchctl bootout gui/$(id -u)/com.tinyml.multipolicy-queue; rm ~/Library/LaunchAgents/com.tinyml.multipolicy-queue.plist
: "${RUN_ROOT:?set RUN_ROOT to the frozen run worktree}"
RUN_ROOT=$(cd "$RUN_ROOT" && pwd)
[ -f "$RUN_ROOT/scripts/jobs/multipolicy_launchd.sh" ] || { echo "no scripts/jobs/multipolicy_launchd.sh in $RUN_ROOT"; exit 1; }
LABEL=com.tinyml.multipolicy-queue
PLIST=$HOME/Library/LaunchAgents/$LABEL.plist
LOG=$RUN_ROOT/results/multipolicy/runner.log
mkdir -p "$RUN_ROOT/results/multipolicy"
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>/bin/bash</string><string>$RUN_ROOT/scripts/jobs/multipolicy_launchd.sh</string></array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>RUN_ROOT</key><string>$RUN_ROOT</string>
    <key>PATH</key><string>/opt/homebrew/anaconda3/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>HF_HUB_OFFLINE</key><string>1</string>
  </dict>
  <key>WorkingDirectory</key><string>$RUN_ROOT</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>300</integer>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
PL
plutil -lint "$PLIST" || exit 1
echo "wrote $PLIST"
if [ "$1" != "--no-load" ]; then
  launchctl bootstrap gui/$(id -u) "$PLIST" && echo "loaded $LABEL (logs: $LOG)"
fi
