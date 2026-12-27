#!/bin/sh
# Build a patched Splash 1.9.2-m1 package. Needs macOS 26.4 or later and the Command Line Tools, not Xcode.
# usage: build.sh SPLASH_SOURCE RELEASE_PACKAGE OUT
#   SPLASH_SOURCE    checkout of github.com/paperniuk/splash at b2a874ef83bcde09ec9ab055658e16cbf1055366, with the patch applied
#   RELEASE_PACKAGE  the unpacked splash-1.9.2-m1 release, whose metallib and Python environment are reused
#   OUT              new folder for the package
set -e
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$1" && pwd); release=$(cd "$2" && pwd); mkdir -p "$3"; out=$(cd "$3" && pwd)
export OBJ="$out/.build"; mkdir -p "$OBJ"; cd "$src"
[ -f runtime/ops/UniformQ4K.hpp ] || { echo "apply engine/splash-1.9.2-m1.patch first"; exit 1; }
python3 -I dev/tools/build_identity.py write --header "$OBJ/BuildIdentity.hpp" --stamp "$OBJ/id.json" >/dev/null
cat > "$OBJ/one.sh" <<'E'
o="$OBJ/$(echo "$1" | tr / _).o"
case "$1" in *main.mm) id="-include $OBJ/BuildIdentity.hpp";; *) id=;; esac
xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -Iruntime -mmacosx-version-min=26.4 -fobjc-arc $id -c "$1" -o "$o"
E
find runtime -name '*.cpp' -o -name '*.mm' | sort | xargs -P "$(sysctl -n hw.ncpu)" -n 1 sh "$OBJ/one.sh"
cp -Rc "$release/" "$out/"
xcrun -sdk macosx clang++ -mmacosx-version-min=26.4 "$OBJ"/*.o -framework Foundation -framework Metal -framework IOKit \
  -framework IOSurface -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework Accelerate -o "$out/engine/splash"
python3 -I "$here/make_overlay.py" "$src" "$out/engine/overlay.metal"
rm -rf "$OBJ"
echo "built $out"
