#!/bin/sh
# Installs AIQ for the current user: the program, a menu entry, the icon, and the .aiq
# file type, so .aiq files open in AIQ on double-click. Run: sh install.sh
set -e
D=$(cd "$(dirname "$0")" && pwd)
BIN="$HOME/.local/bin"
SHARE="${XDG_DATA_HOME:-$HOME/.local/share}"
mkdir -p "$BIN" "$SHARE/applications" "$SHARE/mime/packages" "$SHARE/icons/hicolor/256x256/apps"
install -m 755 "$D/aiq" "$BIN/aiq"
if [ -d "$D/samples" ]; then
  mkdir -p "$SHARE/aiq/samples"
  cp -r "$D/samples/." "$SHARE/aiq/samples/"
fi
install -m 644 "$D/aiq.png" "$SHARE/icons/hicolor/256x256/apps/aiq.png"
cat > "$SHARE/mime/packages/aiq.xml" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
  <mime-type type="image/x-aiq">
    <comment>AIQ image</comment>
    <glob pattern="*.aiq"/>
    <icon name="aiq"/>
  </mime-type>
</mime-info>
XML
cat > "$SHARE/applications/aiq.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=AIQ
Comment=View .aiq images and compress photos
Exec=$BIN/aiq %f
Icon=aiq
Terminal=false
MimeType=image/x-aiq;image/png;image/jpeg;
Categories=Graphics;Viewer;
DESKTOP
update-mime-database "$SHARE/mime" >/dev/null 2>&1 || true
update-desktop-database "$SHARE/applications" >/dev/null 2>&1 || true
gtk-update-icon-cache -q "$SHARE/icons/hicolor" >/dev/null 2>&1 || true
xdg-mime default aiq.desktop image/x-aiq >/dev/null 2>&1 || true
echo "AIQ is installed: find it in your app menu; .aiq files now open in AIQ."
