#!/bin/sh
# Construit les deux DLL avec rustc et rust-lld seuls (ni Visual Studio, ni SDK Windows). Version utilisee : voir RUSTC.txt.
cd "$(dirname "$0")" || exit 1
S="${1:-.}"
LLD=$(cygpath -w "$(rustc --print sysroot | tr -d '\r')/lib/rustlib/x86_64-pc-windows-msvc/bin/rust-lld.exe")
OPT="--edition 2021 -C opt-level=3 -C codegen-units=1 -C panic=abort -C linker-flavor=lld-link -C link-arg=-nodefaultlib -C debuginfo=0 -A static_mut_refs -A unexpected_cfgs"
BASE="+avx2,+fma,+bmi1,+bmi2,+lzcnt,+popcnt"
rustc $OPT -C linker="$LLD" -C target-feature=$BASE dll.rs -o "$S/lfc_avx2.dll" && \
rustc $OPT -C linker="$LLD" -C target-feature=$BASE,+avxvnni dll.rs -o "$S/lfc_vnni.dll"
rm -f "$S"/*.rcgu.o "$S"/*.pdb "$S"/*.lib
