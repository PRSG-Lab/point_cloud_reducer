# 합성 예제 점군

`demo_surface`는 지면·수직 벽·지붕을 흉내 낸 **4,215점의 합성 데이터**입니다. 실제 측량 또는 정확도 검증 자료가 아닙니다. 네 형식 모두 같은 XYZ 좌표를 사용하며 좌표 단위는 m입니다.

- `demo_surface.ply`: binary little endian, XYZ double, RGB, source_id 보존 예제
- `demo_surface.xyz`: 헤더 없음, 공백 구분. 열 순서는 X Y Z R G B source_id
- `demo_surface.las`: LAS 1.4 Point Format 7, RGB·classification·intensity·GPS time·Extra Bytes 예제
- `demo_surface.laz`: 같은 LAS 레코드의 압축 파일

LAS/LAZ의 CRS는 예시 투영좌표 EPSG:32652이며 Z 단위는 m로 확인하십시오. PLY/XYZ는 좌표계 메타데이터가 없으므로 직교좌표 확인과 X/Y/Z 단위 m를 선택합니다.

처음에는 `1/n 목표`, n=5 또는 `최소거리 직접 입력`, r=0.45 m로 실행하십시오. 출력은 별도 폴더에 저장하고 실제 점 개수·간격 검증·원본 필드 보존을 확인할 수 있습니다.
