#!/usr/bin/env bash
# Compiles the kenlm query module into the kraken environment.
#
#   bash install/stacks/kraken.post.sh .venvs/kraken      (install/install.sh calls it)
#
# Source: kenlm 0.3.0, the PyPI source release (SHA-256 checked), compiled with
# KENLM_MAX_ORDER=12. Needs g++ and the zlib headers. The build tools (setuptools, wheel, cmake)
# are pinned with hashes below and exist only in a temporary build environment. The built wheel is
# kept in <venv>/kenlm-build/ so that re-running install.sh reinstalls it without recompiling.
set -euo pipefail

venv="$(cd "$1" && pwd)"
py="$venv/bin/python"
KENLM_VERSION="0.3.0"
KENLM_URL="https://files.pythonhosted.org/packages/source/k/kenlm/kenlm-0.3.0.tar.gz"
KENLM_SHA256="c4628bb9fb63c8a6f9240035b8b037385cfc404cb72e933cf48878291edac1e8"
MAX_ORDER=12
store="$venv/kenlm-build"
stamp="$store/build.txt"

# Loads an order-7 model: a default build (maximum order 6) refuses it.
check_kenlm() {
  "$py" - <<'EOF'
import os
import tempfile

import kenlm

order = 7
grams = {1: ['<unk>', '<s>', '</s>', 'a']}
for n in range(2, order + 1):
    grams[n] = ['<s> ' + ' '.join(['a'] * (n - 1)), ' '.join(['a'] * n)]
lines = ['\\data\\'] + [f'ngram {n}={len(g)}' for n, g in grams.items()] + ['']
for n, entries in grams.items():
    lines.append(f'\\{n}-grams:')
    for gram in entries:
        lines.append(f'-0.5\t{gram}' + ('\t-0.1' if n < order else ''))
    lines.append('')
lines.append('\\end\\')
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, 'order7.arpa')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    model = kenlm.Model(path)
    assert model.order == 7, model.order
    assert model.score('a a a', bos=True, eos=True) < 0
print('kenlm: query module loads order-7 models (built with maximum order >= 7)')
EOF
}

install_stored_wheel() {
  local wheel; wheel="$(ls "$store"/kenlm-"$KENLM_VERSION"-*.whl)"
  uv pip install --quiet --python "$py" --no-deps --reinstall --no-index "$wheel"
}

if [[ -f "$stamp" ]] && ls "$store"/kenlm-"$KENLM_VERSION"-*.whl >/dev/null 2>&1; then
  wheel="$(ls "$store"/kenlm-"$KENLM_VERSION"-*.whl)"
  if [[ "$(cat "$stamp")" == "$KENLM_SHA256 max_order=$MAX_ORDER $(sha256sum "$wheel" | cut -d' ' -f1)" ]]; then
    echo "kenlm: reinstalling the verified wheel built earlier ($(basename "$wheel"))"
    install_stored_wheel
    check_kenlm
    exit 0
  fi
fi

echo "kenlm: building $KENLM_VERSION from source with KENLM_MAX_ORDER=$MAX_ORDER"
work="$(mktemp -d "$venv/.kenlm-work.XXXXXX")"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/tmp" "$work/dist"
curl -fsSL --retry 5 --retry-delay 5 -o "$work/kenlm-$KENLM_VERSION.tar.gz" "$KENLM_URL"
echo "$KENLM_SHA256  $work/kenlm-$KENLM_VERSION.tar.gz" | sha256sum -c --quiet -

cat > "$work/build-constraints.txt" <<'EOF'
cmake==4.4.3 \
    --hash=sha256:09edc3fe8cee225bb2e7f3386199be7832cf5b65ef454827e001c02ec928298e \
    --hash=sha256:25a61850847c46e3268bb54058daa8a9043c91167909203ed19f8fa28223cc31 \
    --hash=sha256:3c2a6c250c411c0529c997de5d3ce18c3d98635cc0725efafb083dc475f3572b \
    --hash=sha256:520ff2ba3afb7a1e34a0ab222c0f4e89ad334dc7462814886e099bdf6ba8cbb3 \
    --hash=sha256:6558aa24eadc83315b0a66ae7570cb24a95147f35a3fff19771e574cecbfe23c \
    --hash=sha256:6bff4e826b3a0e153cfbf53d496f457b9b7d2ad3f16b327686b752609f2a562f \
    --hash=sha256:6c95b37116bb5c714656e4f76931ebdcb739209a1aee91cf51408ccfe137694e \
    --hash=sha256:708ad6b662ee89d3eb2eac02a1afba20ca653139cbe769fed046124d0c6bc050 \
    --hash=sha256:7f1916f8064c9593abf7fd9de6a7be22d826dbef17925e50a161df5196aabd88 \
    --hash=sha256:92a93bc9941cd5f5c8cc9a7da5c40a53f7643fcd2ac75d6c850510cb44945271 \
    --hash=sha256:a21c9f60d530d678659f100445b9c0828467a67d4bb5e8eb76343aca91e80e90 \
    --hash=sha256:a4e0a067f12a8b7869daf7090086029356fc641a0702eddc185cd4477583730a \
    --hash=sha256:ad3b88073f215841ef3eb45e7c7bab4ee3e7f33b7001e1d1b5454ed3f4eb9c9c \
    --hash=sha256:b0c2703ec0a624649dd184c0ac5ee4c7f5fe5ef35eb82f9da44f5a0903adb2b6 \
    --hash=sha256:bae3c4954623ec4d62e62c70443f0da7988b733111c2871fcc6a31ead5137e20 \
    --hash=sha256:c0d2ccd8f83605fedfd688bb37b4cb4008a7ddf6c32321b9c804168031a3cc74 \
    --hash=sha256:cd58e9d3d6b4372d2456da43f2eb74e4ff5fe7d700bbcaede290a09db3790b1e \
    --hash=sha256:d36c9bb471a67970b031d45b29c3b852f14bc8b64ac46b39ccc046fdf652f36d \
    --hash=sha256:f5aead3c09bfa662da5d1d65f6c526a449966314913039ce6de3c0ff82ea9266
packaging==26.3 \
    --hash=sha256:94edc256424af38762eb31306eed28beb9f0efc50a8837492c9d6fd6004aed79 \
    --hash=sha256:d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c
setuptools==84.0.0 \
    --hash=sha256:51a52592b3b99e102b609654876bd65f19f999935166d1352678931132b0c670 \
    --hash=sha256:f4695c21257f0d9b537ec2692c941d02ee143b7cc1276941349a546573b2ef73
wheel==0.48.0 \
    --hash=sha256:3217dcc807155e45db462d7ef2431f5ddda0d7273b700d05a67b271ceb1287ab \
    --hash=sha256:94800765601e9171bf5d58d066e640662842bcedcbab982b2c90787a2c987322
EOF

# --no-cache: a wheel built earlier with another maximum order must never be reused.
TMPDIR="$work/tmp" MAX_ORDER="$MAX_ORDER" uv build --quiet --wheel --no-cache --require-hashes \
  --build-constraints "$work/build-constraints.txt" --python "$py" \
  --out-dir "$work/dist" "$work/kenlm-$KENLM_VERSION.tar.gz"

rm -rf "$store" && mkdir -p "$store"
mv "$work"/dist/kenlm-"$KENLM_VERSION"-*.whl "$store"/
wheel="$(ls "$store"/kenlm-"$KENLM_VERSION"-*.whl)"
install_stored_wheel
check_kenlm
echo "$KENLM_SHA256 max_order=$MAX_ORDER $(sha256sum "$wheel" | cut -d' ' -f1)" > "$stamp"
echo "kenlm: built and installed $(basename "$wheel")"
