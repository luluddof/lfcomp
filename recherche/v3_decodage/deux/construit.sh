#!/bin/sh
# Essai a deux flux : construit ../natif/lfc_deux.dll
cd "$(dirname "$0")"
LLD=$(cygpath -w "$(rustc --print sysroot | tr -d '\r')/lib/rustlib/x86_64-pc-windows-msvc/bin/rust-lld.exe")
rustc --edition 2021 -C opt-level=3 -C codegen-units=1 -C panic=abort -C linker-flavor=lld-link -C link-arg=-nodefaultlib -C debuginfo=0 -A static_mut_refs -A unexpected_cfgs -C linker="$LLD" -C target-feature=+avx2,+fma,+bmi1,+bmi2,+lzcnt,+popcnt,+avxvnni dll.rs -o ../natif/lfc_deux.dll
rm -f ../natif/*.pdb ../natif/*.lib
