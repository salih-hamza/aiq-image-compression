#!/bin/bash
# Builds AIQ.app (opens .aiq files on double-click) and AIQ-macos.dmg.
# usage: make_app.sh <aiq binary> <version> <out dir> [jxl bin dir]
set -euo pipefail
BIN=$1; VER=$2; OUT=$3; JXL_DIR=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"
APP="$OUT/AIQ.app"
rm -rf "$APP"
osacompile -o "$APP" "$HERE/launcher.applescript"
install -m 755 "$BIN" "$APP/Contents/Resources/aiq"
if [ -n "$JXL_DIR" ] && [ -x "$JXL_DIR/cjxl" ] && [ -x "$JXL_DIR/djxl" ]; then
  mkdir -p "$APP/Contents/Resources/jxl"
  install -m 755 "$JXL_DIR/cjxl" "$APP/Contents/Resources/jxl/cjxl"
  install -m 755 "$JXL_DIR/djxl" "$APP/Contents/Resources/jxl/djxl"
fi
cp -R "$ROOT/samples" "$APP/Contents/Resources/samples"
cp "$ROOT/assets/aiq.icns" "$APP/Contents/Resources/applet.icns"
rm -f "$APP/Contents/Resources/Assets.car"

P="$APP/Contents/Info.plist"
PB=/usr/libexec/PlistBuddy
put() { $PB -c "Set :$1 $3" "$P" 2>/dev/null || $PB -c "Add :$1 $2 $3" "$P"; }
put CFBundleIdentifier string com.salihhamza.aiq
put CFBundleName string AIQ
put CFBundleDisplayName string AIQ
put CFBundleShortVersionString string "$VER"
put CFBundleVersion string "$VER"
put CFBundleIconFile string applet
put NSHighResolutionCapable bool true
$PB -c "Delete :CFBundleIconName" "$P" 2>/dev/null || true
$PB -c "Delete :CFBundleDocumentTypes" "$P" 2>/dev/null || true
$PB -c "Delete :UTExportedTypeDeclarations" "$P" 2>/dev/null || true

# the .aiq file type
$PB -c "Add :UTExportedTypeDeclarations array" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0 dict" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeIdentifier string com.salihhamza.aiq.image" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeDescription string AIQ image" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeIconFile string applet" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeConformsTo array" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeConformsTo:0 string public.data" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeConformsTo:1 string public.image" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeTagSpecification dict" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeTagSpecification:public.filename-extension array" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeTagSpecification:public.filename-extension:0 string aiq" "$P"
$PB -c "Add :UTExportedTypeDeclarations:0:UTTypeTagSpecification:public.mime-type string image/x-aiq" "$P"

# AIQ opens .aiq files (owner) and can open PNG / JPEG photos to compress them
$PB -c "Add :CFBundleDocumentTypes array" "$P"
$PB -c "Add :CFBundleDocumentTypes:0 dict" "$P"
$PB -c "Add :CFBundleDocumentTypes:0:CFBundleTypeName string AIQ image" "$P"
$PB -c "Add :CFBundleDocumentTypes:0:CFBundleTypeRole string Viewer" "$P"
$PB -c "Add :CFBundleDocumentTypes:0:LSHandlerRank string Owner" "$P"
$PB -c "Add :CFBundleDocumentTypes:0:CFBundleTypeIconFile string applet" "$P"
$PB -c "Add :CFBundleDocumentTypes:0:LSItemContentTypes array" "$P"
$PB -c "Add :CFBundleDocumentTypes:0:LSItemContentTypes:0 string com.salihhamza.aiq.image" "$P"
$PB -c "Add :CFBundleDocumentTypes:1 dict" "$P"
$PB -c "Add :CFBundleDocumentTypes:1:CFBundleTypeName string Photo" "$P"
$PB -c "Add :CFBundleDocumentTypes:1:CFBundleTypeRole string Viewer" "$P"
$PB -c "Add :CFBundleDocumentTypes:1:LSHandlerRank string Alternate" "$P"
$PB -c "Add :CFBundleDocumentTypes:1:LSItemContentTypes array" "$P"
$PB -c "Add :CFBundleDocumentTypes:1:LSItemContentTypes:0 string public.png" "$P"
$PB -c "Add :CFBundleDocumentTypes:1:LSItemContentTypes:1 string public.jpeg" "$P"
plutil -lint "$P"

# ad-hoc signature (the plist and resources changed after osacompile signed the applet)
codesign --force --sign - "$APP/Contents/Resources/aiq"
if [ -d "$APP/Contents/Resources/jxl" ]; then
  codesign --force --sign - "$APP/Contents/Resources/jxl/cjxl"
  codesign --force --sign - "$APP/Contents/Resources/jxl/djxl"
fi
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

# disk image: AIQ.app + a link to Applications to drag it into
STAGE=$(mktemp -d)
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
cp "$ROOT/docs/HOW_TO_USE.txt" "$STAGE/"
hdiutil create -volname AIQ -srcfolder "$STAGE" -ov -format UDZO "$OUT/AIQ-macos.dmg"
rm -rf "$STAGE"
echo "built $APP and $OUT/AIQ-macos.dmg"
