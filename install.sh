#!/bin/sh
# Install the rc image compressor from GitHub Releases.
#
#   curl -fsSL https://raw.githubusercontent.com/coder-11125/rust-compress/main/install.sh | sh
#
# Environment variables:
#   RC_VERSION      Release tag to install, e.g. v0.1.0 (default: latest)
#   RC_VARIANT      x86_64 only: `base` (runs on any x86_64 processor) or `haswell` (needs AVX2, FMA and BMI2, i.e.
#                   Intel Haswell / AMD Excavator from 2013 on, and uses about 18% less CPU time). By default the
#                   base build is installed on a processor that cannot run the haswell one, and you are asked on a
#                   processor that can (the haswell one is chosen when there is no terminal to ask on).
#   RC_INSTALL_DIR  Directory to install the binary into
#                   (default: /usr/local/bin when writable, otherwise ~/.local/bin)
set -eu

REPO="coder-11125/rust-compress"
BIN="rc"

info() { printf '%s\n' "$*" >&2; }
err() { printf 'error: %s\n' "$*" >&2; exit 1; }

need() { command -v "$1" >/dev/null 2>&1 || err "required command not found: $1"; }
need curl
need tar
need uname

case $(uname -s) in
    Linux) os=unknown-linux-gnu ;;
    Darwin) os=apple-darwin ;;
    *)
        err "unsupported operating system: $(uname -s) (Windows users: download the .zip asset from the releases page)"
        ;;
esac

case $(uname -m) in
    x86_64 | amd64) arch=x86_64 ;;
    arm64 | aarch64) arch=aarch64 ;;
    *) err "unsupported architecture: $(uname -m)" ;;
esac

target="${arch}-${os}"
version=${RC_VERSION:-latest}

# Whether the processor has AVX2, FMA and BMI2, which the haswell build is compiled for. Unknown counts as no.
cpu_is_haswell() {
    flags=
    case $os in
        unknown-linux-gnu)
            flags=$(grep -m 1 -i '^flags' /proc/cpuinfo 2>/dev/null | cut -d : -f 2 | tr 'A-Z' 'a-z') || flags=
            ;;
        apple-darwin)
            flags=$(printf '%s %s' "$(sysctl -n machdep.cpu.features 2>/dev/null || true)" \
                "$(sysctl -n machdep.cpu.leaf7_features 2>/dev/null || true)" | tr 'A-Z' 'a-z') || flags=
            ;;
    esac
    for want in avx2 fma bmi2; do
        case " $flags " in
            *" $want "*) ;;
            *) return 1 ;;
        esac
    done
}

# Ask which build to install with an arrow-key menu on the terminal; the answer is left in $variant.
choose_variant() {
    tty=/dev/tty
    saved=$(stty -g <"$tty")
    # Put the terminal back however we leave.
    trap 'stty "$saved" <"$tty" 2>/dev/null; printf "\033[?25h" >"$tty"' EXIT
    trap 'exit 130' INT TERM HUP
    stty -icanon -echo min 1 time 0 <"$tty"
    printf '\033[?25l' >"$tty"
    sel=0
    first=1
    while :; do
        if [ "$first" = 1 ]; then first=0; else printf '\033[3A' >"$tty"; fi
        printf '\033[2K\rChoose the build of rc to install (Up/Down to move, Enter to select):\n' >"$tty"
        if [ "$sel" = 0 ]; then mark='>'; else mark=' '; fi
        printf '\033[2K\r %s haswell  about 18%% less CPU time; needs AVX2, FMA and BMI2 (your processor has them)\n' "$mark" >"$tty"
        if [ "$sel" = 1 ]; then mark='>'; else mark=' '; fi
        printf '\033[2K\r %s base     runs on any x86_64 processor\n' "$mark" >"$tty"
        key=$(dd bs=1 count=1 <"$tty" 2>/dev/null | od -An -tx1 | tr -d ' \n')
        case $key in
            1b)
                # An arrow key is ESC [ A (up) or ESC [ B (down); some terminals send ESC O A / ESC O B.
                rest=$(dd bs=1 count=2 <"$tty" 2>/dev/null | od -An -tx1 | tr -d ' \n')
                case $rest in
                    5b41 | 4f41) sel=0 ;;
                    5b42 | 4f42) sel=1 ;;
                esac
                ;;
            6b | 77) sel=0 ;; # k, w
            6a | 73) sel=1 ;; # j, s
            31) sel=0; break ;;
            32) sel=1; break ;;
            0a | 0d) break ;;
            71 | 03) exit 130 ;; # q, Ctrl-C
            "") err "no answer from the terminal; set RC_VARIANT=base or RC_VARIANT=haswell" ;;
        esac
    done
    if [ "$sel" = 0 ]; then variant=haswell; else variant=base; fi
    stty "$saved" <"$tty" 2>/dev/null
    printf '\033[?25h' >"$tty"
    trap - EXIT INT TERM HUP
}

# The two x86_64 builds; every other platform has one.
variant=base
if [ "$arch" = x86_64 ]; then
    case ${RC_VARIANT:-} in
        "" | base | haswell) ;;
        *) err "RC_VARIANT must be base or haswell, not ${RC_VARIANT}" ;;
    esac
    if cpu_is_haswell; then
        if [ -n "${RC_VARIANT:-}" ]; then
            variant=$RC_VARIANT
        elif (: <>/dev/tty) 2>/dev/null; then
            choose_variant
        else
            info "No terminal to ask on; installing the haswell build (RC_VARIANT=base for the base one)."
            variant=haswell
        fi
    else
        [ "${RC_VARIANT:-}" != haswell ] ||
            err "RC_VARIANT=haswell needs a processor with AVX2, FMA and BMI2, and this one does not report them"
        info "This processor does not report AVX2, FMA and BMI2; installing the base build."
    fi
fi
suffix=
[ "$variant" = haswell ] && suffix=-haswell

if [ "$version" = latest ]; then
    # The "latest" URL redirects to /releases/tag/<tag>; take the last path component.
    url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest") ||
        err "could not reach GitHub to resolve the latest release"
    version=${url##*/}
    [ -n "$version" ] && [ "$version" != latest ] ||
        err "could not determine the latest release tag"
fi

asset="rust-compress-${version}-${target}${suffix}.tar.gz"
download="https://github.com/$REPO/releases/download/$version/$asset"

if [ -n "${RC_INSTALL_DIR:-}" ]; then
    dir=$RC_INSTALL_DIR
elif [ -d /usr/local/bin ] && [ -w /usr/local/bin ]; then
    dir=/usr/local/bin
else
    dir="$HOME/.local/bin"
fi

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d ' ' -f 1
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$1" | awk '{print $NF}'
    else
        err "no SHA-256 tool found (need sha256sum, shasum or openssl)"
    fi
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

info "Downloading $asset ..."
curl -fsSL --proto '=https' --retry 3 --retry-delay 2 --connect-timeout 20 "$download" -o "$tmp/$asset" ||
    err "download failed: $download"

curl -fsSL --proto '=https' --retry 3 --retry-delay 2 --connect-timeout 20 "$download.sha256" -o "$tmp/$asset.sha256" 2>/dev/null ||
    err "no checksum published for $asset; refusing to install an unverified binary"
expected=$(cut -d ' ' -f 1 "$tmp/$asset.sha256")
actual=$(sha256 "$tmp/$asset")
[ "$expected" = "$actual" ] || err "checksum mismatch for $asset"

mkdir -p "$dir" || err "could not create $dir"
tar -xzf "$tmp/$asset" -C "$tmp"
src="$tmp/${asset%.tar.gz}/$BIN"
[ -f "$src" ] || src=$(find "$tmp" -type f -name "$BIN" -print | head -n 1)
[ -n "$src" ] && [ -f "$src" ] || err "archive did not contain the $BIN binary"

if ! cp "$src" "$dir/$BIN" 2>/dev/null; then
    err "could not write to $dir (set RC_INSTALL_DIR to a writable directory)"
fi
chmod 755 "$dir/$BIN"

info "Installed $BIN $version ($variant build) to $dir/$BIN"
case ":${PATH:-}:" in
    *":$dir:"*) ;;
    *) info "note: $dir is not on your PATH" ;;
esac
