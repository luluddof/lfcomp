#!/bin/sh
# Construit le decodeur natif avec rustc et rust-lld seuls (ni Visual Studio, ni SDK Windows).
cd "$(dirname "$0")"
LLD=$(cygpath -w "$(rustc --print sysroot | tr -d '\r')/lib/rustlib/x86_64-pc-windows-msvc/bin/rust-lld.exe")
OPT="--edition 2021 -C opt-level=3 -C codegen-units=1 -C panic=abort -C linker-flavor=lld-link -C link-arg=-nodefaultlib -C debuginfo=0 -A static_mut_refs -A unexpected_cfgs"
BASE="+avx2,+fma,+bmi1,+bmi2,+lzcnt,+popcnt"
rustc $OPT -C linker="$LLD" -C target-feature=$BASE dll.rs -o lfc_avx2.dll && \
rustc $OPT -C linker="$LLD" -C target-feature=$BASE,+avxvnni dll.rs -o lfc_vnni.dll
for g in fin debut; do rustc $OPT -C linker="$LLD" -C target-feature=$BASE,+avxvnni --cfg garde --cfg garde_$g dll.rs -o garde_$g.dll; done
[ -f poids2.bin ] && rustc $OPT -C linker="$LLD" -C target-feature=$BASE -C link-arg=-subsystem:console -C link-arg=-entry:mainCRTStartup exe.rs -o lfcdec.exe
rm -f *.rcgu.o *.pdb *.lib
