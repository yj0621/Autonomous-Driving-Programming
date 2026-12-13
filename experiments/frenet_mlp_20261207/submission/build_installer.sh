#!/usr/bin/env bash
# install_final_demo.sh 생성기
#
# installer_header.sh 뒤에 저장소 전체(.git 포함)를 tar.gz payload로 붙여
# 자체 설치 파일을 만든다. 헤더의 __PAYLOAD_SHA256__ 자리에 payload 해시를
# 기록하므로, 설치 시 헤더가 전송 중 손상 여부를 검사한다.
#
# 사용법: bash build_installer.sh <race_stack 저장소 경로> [출력 파일=install_final_demo.sh]
set -euo pipefail

SRC=$(readlink -f "${1:?사용법: bash build_installer.sh <저장소 경로> [출력 파일]}")
OUT=$(readlink -f "${2:-install_final_demo.sh}")
HEADER="$SRC/experiments/frenet_mlp_20261207/submission/installer_header.sh"
[ -f "$HEADER" ] || { echo "헤더 없음: $HEADER" >&2; exit 1; }

# 커밋된 상태만 묶는다. 설치 시 git_commit_history.txt가 이 저장소 기록으로
# 생성되므로, 기록에 없는 변경이 섞이면 제출 코드와 이력이 어긋난다.
if [ -n "$(git -C "$SRC" status --porcelain)" ]; then
  echo "커밋되지 않은 변경이 있습니다. 커밋 후 다시 실행하세요." >&2
  exit 1
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# 용량 검사: 임시 payload + 출력 파일이 저장소 크기의 약 2배를 차지한다.
# (공간 부족으로 반쯤 쓰인 설치 파일이 만들어지는 것을 막는다.)
NEED=$(( $(du -sb "$SRC" | cut -f1) * 2 ))
for dir in "$TMP" "$(dirname "$OUT")"; do
  AVAIL=$(df --output=avail -B1 "$dir" | tail -1)
  if [ "$AVAIL" -lt "$NEED" ]; then
    echo "디스크 공간 부족: $dir 여유 $((AVAIL / 1048576))MB < 필요 $((NEED / 1048576))MB" >&2
    exit 1
  fi
done

tar -C "$SRC" -czf "$TMP/payload.tgz" .
SHA=$(sha256sum "$TMP/payload.tgz" | cut -d' ' -f1)
sed "s/__PAYLOAD_SHA256__/$SHA/" "$HEADER" > "$OUT"
cat "$TMP/payload.tgz" >> "$OUT"
chmod 755 "$OUT"
echo "생성: $OUT ($(du -h "$OUT" | cut -f1)), payload sha256=$SHA"
