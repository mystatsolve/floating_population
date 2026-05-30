# -*- coding: utf-8 -*-
# ============================================================================
#  파일 인코딩 선언(맨 윗줄): 이 소스코드 안에 한글 주석이 있어도
#  파이썬이 깨지지 않고 읽도록 'utf-8' 이라고 알려주는 줄입니다.
# ============================================================================
"""
유동인구(流動人口) 카운팅 + 이동경로 추적 프로그램
====================================================

[이 프로그램이 하는 일 — 한 문장 요약]
CCTV 같은 영상에서 "지나다니는 사람"을 자동으로 찾아내고(탐지),
각 사람에게 번호표(ID)를 붙여 따라다니며(추적),
 ① 시간대별로 몇 명이 지나갔는지 세고(카운팅)
 ② 각 사람이 어디로 움직였는지 경로(자취)를 그려줍니다.

[핵심 기술 2가지 — 비전공자용 비유]
 1) YOLO  : 사진 한 장에서 "여기 사람, 저기 사람" 하고 네모상자로 집어주는 'AI 눈'.
            (You Only Look Once 의 약자. 빠르고 정확한 객체 탐지 모델)
 2) ByteTrack : 앞 프레임의 '사람'과 뒷 프레임의 '사람'이 동일 인물인지 연결해주는
            'AI 기억력'. 덕분에 같은 사람을 두 번 세지 않고 ID를 유지합니다.

[왜 ID(번호표)가 중요한가?]
영상은 1초에 여러 장의 사진(프레임)으로 이루어져 있습니다.
번호표가 없으면 같은 사람이 100장에 나오면 100명으로 잘못 셉니다.
ByteTrack이 "이 사람은 아까 그 3번 사람" 이라고 알려주므로,
"서로 다른 번호표의 개수 = 실제 지나간 사람 수(유동인구)" 가 됩니다.

[결과물 — output/ 폴더에 저장됨]
 - annotated.mp4          : 네모상자 + ID + 이동궤적 + 시각/인원 정보가 그려진 결과 영상
 - tracks_raw.csv         : 프레임마다 누가 어디 있었는지 전부 적은 원시 기록표(엑셀로 열림)
 - counts_by_interval.csv : 시간 구간(예: 30초)별 인원 집계표
 - counts_by_interval.png : 위 집계표를 막대그래프로 그린 이미지
 - trajectories.png       : 모든 사람의 이동경로를 한 장에 겹쳐 그린 이미지
 - summary.txt            : 사람이 읽기 좋은 요약 리포트

[사용법 — 터미널(명령창)에서]
  python people_counter.py                         # 기본 영상으로 실행
  python people_counter.py --video "영상경로.mp4"   # 다른 영상으로 실행
  python people_counter.py --interval 60           # 60초 단위로 집계
  python people_counter.py --model yolo11s.pt      # 더 정확한(무거운) 모델 사용
"""

# ----------------------------------------------------------------------------
#  [1] 라이브러리 불러오기(import)
#  - 다른 사람이 미리 만들어둔 '도구상자'를 가져와 쓰는 단계입니다.
# ----------------------------------------------------------------------------
import os                                   # 파일 경로/폴더 다루기(존재 확인, 폴더 만들기 등)
import argparse                             # 터미널에서 받은 옵션(--video 등)을 해석하는 도구
from datetime import datetime, timedelta    # 날짜/시간 계산(촬영 시작시각 + 경과시간 등)
from collections import defaultdict         # '키가 없으면 자동으로 빈 리스트를 만들어주는' 똑똑한 딕셔너리

import cv2                                  # OpenCV: 영상 읽기/쓰기, 그림 그리기(네모/선/글자) 담당
import numpy as np                          # 숫자 배열 계산용(좌표, 색상표 등)
import pandas as pd                         # 표(table) 데이터 처리 + CSV 저장 담당(엑셀 같은 것)
import matplotlib                           # 그래프(막대그래프, 경로 그림) 그리는 도구

matplotlib.use("Agg")                       # 'Agg'=화면 없이 이미지 파일로만 저장하는 모드(서버/배치용)
import matplotlib.pyplot as plt             # 실제 그래프를 그릴 때 쓰는 모듈(보통 plt 라고 줄여 씀)
from ultralytics import YOLO                # YOLO 모델과 ByteTrack 추적 기능이 들어있는 패키지


# ----------------------------------------------------------------------------
#  [2] 파일 이름에서 '촬영 시작 시각'을 뽑아내는 함수
#  - 예: 2021-08-01_09-12-00_sun_sunny_out_ja-ma_C0041.mp4
#        → 맨 앞 19글자 "2021-08-01_09-12-00" 이 촬영 시작 날짜/시각입니다.
#  - 이렇게 하면 영상 시간(0초, 1초...)을 실제 시계 시각(09:12:00 ...)으로 바꿀 수 있습니다.
# ----------------------------------------------------------------------------
def parse_start_time(video_path: str) -> datetime:
    """파일명 앞부분(YYYY-MM-DD_HH-MM-SS)을 날짜/시간 객체로 변환해 돌려준다."""
    name = os.path.basename(video_path)     # 전체 경로에서 '파일 이름'만 떼어냄
    try:
        date_str = name[:19]                # 앞에서 19글자만 자름 → "2021-08-01_09-12-00"
        # strptime: 문자열을 정해진 형식에 맞춰 '진짜 날짜/시간'으로 해석
        return datetime.strptime(date_str, "%Y-%m-%d_%H-%M-%S")
    except Exception:
        # 혹시 파일명 형식이 달라 실패하면, 에러로 멈추지 말고 임의 기준시각(2000-01-01)을 사용
        return datetime(2000, 1, 1, 0, 0, 0)


# ----------------------------------------------------------------------------
#  [3] 메인 함수 — 실제 작업이 처음부터 끝까지 이어지는 곳
# ----------------------------------------------------------------------------
def main():
    # ------------------------------------------------------------------ #
    #  [3-1] 터미널에서 받을 옵션(인자)들을 정의
    #  - default = 아무것도 안 주면 사용할 기본값
    #  - 예) python people_counter.py --interval 60  → interval 이 60이 됨
    # ------------------------------------------------------------------ #
    ap = argparse.ArgumentParser(description="유동인구 카운팅 및 이동경로 추적")
    ap.add_argument(
        "--video",
        default=r"C:\Users\user\Desktop\PROJECT\polar_ecg\population\2021-08-01_09-12-00_sun_sunny_out_ja-ma_C0041.mp4",
        help="입력 영상 경로",
    )
    ap.add_argument("--model", default="yolo11n.pt", help="YOLO 모델 파일(n<s<m<l<x 순으로 정확/무거움)")
    ap.add_argument("--conf", type=float, default=0.30, help="탐지 신뢰도 임계값(0~1). 높이면 확실한 것만 잡음")
    ap.add_argument("--iou", type=float, default=0.50, help="겹친 상자 정리(NMS) 기준값")
    ap.add_argument("--imgsz", type=int, default=1280, help="AI에 넣을 이미지 크기. 크면 작은 사람도 잘 잡지만 느려짐")
    ap.add_argument("--interval", type=int, default=30, help="몇 초 단위로 인원을 집계할지(초)")
    ap.add_argument("--trail", type=int, default=30, help="영상 위 이동궤적을 몇 프레임 분량 보여줄지(꼬리 길이)")
    ap.add_argument("--outdir", default=None, help="결과 저장 폴더(미지정 시 영상 옆 output 폴더)")
    ap.add_argument("--device", default=0, help="추론 장치(0=GPU 그래픽카드, 'cpu'=CPU)")
    args = ap.parse_args()                  # 위에서 정의한 옵션들을 실제로 읽어들임

    # ------------------------------------------------------------------ #
    #  [3-2] 입력 영상 확인 & 결과 폴더 준비
    # ------------------------------------------------------------------ #
    video_path = args.video
    if not os.path.exists(video_path):      # 영상 파일이 진짜 있는지 확인
        raise FileNotFoundError(video_path) # 없으면 친절히 에러 내고 멈춤

    base_dir = os.path.dirname(os.path.abspath(video_path))   # 영상이 들어있는 폴더 경로
    outdir = args.outdir or os.path.join(base_dir, "output")  # 결과 폴더(지정 없으면 'output')
    os.makedirs(outdir, exist_ok=True)      # 결과 폴더가 없으면 새로 만듦(있으면 그냥 둠)

    start_time = parse_start_time(video_path)   # 파일명에서 촬영 시작 시각 추출

    # ------------------------------------------------------------------ #
    #  [3-3] 영상의 기본 정보 읽기(가로/세로 크기, 초당 프레임 수, 총 프레임 수)
    #  - cv2.VideoCapture: 영상 파일을 여는 '재생기' 같은 객체
    # ------------------------------------------------------------------ #
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0             # FPS: 1초당 사진(프레임) 장수
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))      # 영상 가로 픽셀 수
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))    # 영상 세로 픽셀 수
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 총 프레임(사진) 개수

    # 경로 그림(trajectories.png)의 '배경'으로 쓰기 위해 첫 프레임 한 장을 따로 저장
    first_frame = None
    ok, fr = cap.read()                     # 첫 프레임 한 장 읽기 (ok=성공여부, fr=이미지)
    if ok:
        first_frame = fr.copy()             # 원본이 바뀌지 않도록 복사본을 보관
    cap.release()                           # 정보만 확인했으니 재생기를 닫음(자원 반납)

    # 진행 상황을 사람이 보기 좋게 출력
    print(f"[INFO] 영상      : {os.path.basename(video_path)}")
    print(f"[INFO] 해상도    : {width}x{height}, fps={fps}, frames={total_frames}")
    print(f"[INFO] 시작시각  : {start_time:%Y-%m-%d %H:%M:%S}")
    print(f"[INFO] 집계구간  : {args.interval}초")
    print(f"[INFO] 결과폴더  : {outdir}")

    # ------------------------------------------------------------------ #
    #  [3-4] 결과 영상을 '쓰기' 위한 준비
    #  - VideoWriter: 그림을 그린 프레임들을 다시 mp4 영상으로 저장하는 '녹화기'
    #  - fourcc: 영상 압축 코덱 종류('mp4v'는 mp4 기본 코덱)
    # ------------------------------------------------------------------ #
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video_path = os.path.join(outdir, "annotated.mp4")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    # ------------------------------------------------------------------ #
    #  [3-5] YOLO 모델 불러오기
    #  - 파일(yolo11n.pt)이 없으면 자동으로 인터넷에서 내려받습니다(최초 1회).
    # ------------------------------------------------------------------ #
    model = YOLO(args.model)

    # ------------------------------------------------------------------ #
    #  [3-6] ID별 '고정 색상표' 만들기
    #  - 같은 사람(같은 ID)은 항상 같은 색으로 그려야 눈으로 따라가기 쉽습니다.
    #  - 미리 2048가지 무작위 색을 만들어두고, ID 번호로 색을 골라 씁니다.
    #  - seed=42 로 고정 → 실행할 때마다 같은 색이 나오게 함(재현성).
    # ------------------------------------------------------------------ #
    rng = np.random.default_rng(42)
    palette = rng.integers(60, 256, size=(2048, 3)).tolist()  # 너무 어둡지 않게 60~255 사이 색

    def color_for(tid: int):
        """ID 번호를 넣으면 그 ID에 해당하는 (파랑,초록,빨강) 색을 돌려준다."""
        # OpenCV는 색을 'BGR(파랑-초록-빨강)' 순서로 다룹니다(RGB가 아님에 주의!)
        b, g, r = palette[int(tid) % len(palette)]   # % 나머지연산: ID가 커도 색표 범위 안에서 순환
        return int(b), int(g), int(r)

    # ------------------------------------------------------------------ #
    #  [3-7] 결과를 차곡차곡 모아둘 '메모장'들 준비
    # ------------------------------------------------------------------ #
    records = []                          # 프레임별 모든 탐지 기록(나중에 CSV로 저장)
    track_history = defaultdict(list)     # {ID: [(x,y), ...]} 영상에 그릴 '최근 꼬리' 좌표
    full_paths = defaultdict(list)        # {ID: [(x,y), ...]} 경로 그림용 '전체' 좌표
    id_first_frame = {}                   # {ID: 처음 등장한 프레임 번호}
    id_last_frame = {}                    # {ID: 마지막 등장한 프레임 번호}

    # ------------------------------------------------------------------ #
    #  [3-8] 핵심! 영상을 한 프레임씩 흘려보내며 '탐지 + 추적' 수행
    #  - model.track(...): YOLO 탐지와 ByteTrack 추적을 한 번에 해주는 기능
    #     · classes=[0]   : 80가지 사물 중 0번 'person(사람)'만 찾기
    #     · persist=True  : 프레임이 넘어가도 ID(번호표)를 계속 유지
    #     · stream=True   : 결과를 한꺼번에 말고 '한 프레임씩' 받아 메모리 절약
    #     · tracker=...   : 'bytetrack.yaml' 추적 알고리즘 설정 파일
    # ------------------------------------------------------------------ #
    results = model.track(
        source=video_path,
        classes=[0],                      # 0 = 사람만 (자동차/가방 등은 무시)
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        tracker="bytetrack.yaml",
        persist=True,
        stream=True,
        device=args.device,
        verbose=False,                    # YOLO 자체 로그는 끄고, 우리가 만든 로그만 보이게
    )

    # 프레임 번호를 0부터 세기 시작(0번 프레임 = 영상 맨 첫 장면 = 촬영 시작시각)
    frame_idx = 0
    for res in results:                   # res = 한 프레임에 대한 탐지/추적 결과
        frame = res.orig_img.copy()       # 그 프레임의 원본 이미지(그 위에 그림을 그릴 것)

        # 이 프레임이 '영상 시작 후 몇 초'인지, '실제 시각'은 언제인지 계산
        t_sec = frame_idx / fps                          # 경과 시간(초) = 프레임번호 ÷ 초당프레임
        timestamp = start_time + timedelta(seconds=t_sec)  # 실제 시각 = 시작시각 + 경과초
        interval_idx = int(t_sec // args.interval)       # 몇 번째 시간구간인지(// 는 몫만 취함)

        boxes = res.boxes                 # 이 프레임에서 찾은 모든 '사람 상자'들의 묶음

        # boxes.id 가 있을 때만(=추적 ID가 붙은 사람이 있을 때만) 처리
        if boxes is not None and boxes.id is not None:
            # GPU 메모리 위의 결과를 CPU(넘파이 배열)로 옮겨 다루기 쉽게 변환
            xyxy = boxes.xyxy.cpu().numpy()              # 각 상자의 [좌상단x, 좌상단y, 우하단x, 우하단y]
            ids = boxes.id.cpu().numpy().astype(int)     # 각 상자의 ID(번호표) — 정수로 변환
            confs = boxes.conf.cpu().numpy()             # 각 상자의 신뢰도(얼마나 확실한 사람인지)

            # zip: 상자/ID/신뢰도를 한 사람씩 짝지어 반복
            for (x1, y1, x2, y2), tid, cf in zip(xyxy, ids, confs):
                # 사람의 '발 위치'를 대표 좌표로 사용
                #  - 가로(cx): 상자의 중앙 = (왼쪽x + 오른쪽x) / 2
                #  - 세로(by): 상자의 바닥 = 아래쪽 y (사람이 서 있는 지점에 가장 가까움)
                cx = float((x1 + x2) / 2.0)   # 중심 x
                by = float(y2)                # 발(하단) y
                gx = cx                       # ground x (지면상 가로 위치)
                gy = by                       # ground y (지면상 세로 위치)

                # (a) 원시 기록표에 이번 탐지 1건을 추가(나중에 CSV로 저장)
                records.append(
                    {
                        "frame": frame_idx,                          # 프레임 번호
                        "time_sec": round(t_sec, 3),                 # 경과 시간(초)
                        "timestamp": timestamp.strftime("%H:%M:%S"), # 실제 시각(시:분:초)
                        "interval_idx": interval_idx,                # 몇 번째 시간구간
                        "id": int(tid),                              # 사람 ID
                        "x1": round(float(x1), 1),                   # 상자 좌표들
                        "y1": round(float(y1), 1),
                        "x2": round(float(x2), 1),
                        "y2": round(float(y2), 1),
                        "foot_x": round(gx, 1),                      # 발 위치 x
                        "foot_y": round(gy, 1),                      # 발 위치 y
                        "conf": round(float(cf), 3),                 # 신뢰도
                    }
                )

                # (b) 경로/궤적 좌표 쌓기
                full_paths[tid].append((gx, gy))             # 전체 경로(그림용)에 좌표 추가
                track_history[tid].append((int(gx), int(gy)))  # 영상 위 '꼬리'용 좌표 추가
                if len(track_history[tid]) > args.trail:     # 꼬리가 너무 길어지면
                    track_history[tid].pop(0)                # 가장 오래된 좌표 1개 버림
                # 등장/퇴장 프레임 기록(처음 본 프레임은 한 번만 저장)
                id_first_frame.setdefault(int(tid), frame_idx)
                id_last_frame[int(tid)] = frame_idx

                # (c) 화면에 그리기 ① 사람 네모상자
                c = color_for(tid)                           # 이 ID의 고정 색
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)

                # (c) 화면에 그리기 ② ID 글자(상자 위에 배경 깔고 글자 얹기)
                label = f"ID {int(tid)}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)  # 글자 크기 측정
                cv2.rectangle(frame, (int(x1), int(y1) - th - 6), (int(x1) + tw, int(y1)), c, -1)  # 글자 배경
                cv2.putText(frame, label, (int(x1), int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)  # 검은 글자

                # (c) 화면에 그리기 ③ 이동 궤적(최근 좌표들을 선으로 연결)
                pts = track_history[tid]
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], c, 2)   # 앞 점과 뒷 점을 선으로 잇기
                cv2.circle(frame, (int(gx), int(gy)), 3, c, -1) # 현재 발 위치에 점 찍기

        # (d) 화면 상단에 정보 막대(HUD) 그리기: 현재 시각 / 화면 속 인원 / 누적 인원
        cur_count = 0 if (boxes is None or boxes.id is None) else len(boxes.id)  # 지금 화면에 보이는 사람 수
        hud = (f"{timestamp:%H:%M:%S}  |  frame {frame_idx+1}/{total_frames}  "
               f"|  on-screen: {cur_count}  |  total unique: {len(full_paths)}")
        cv2.rectangle(frame, (0, 0), (width, 40), (0, 0, 0), -1)  # 검은 띠 배경
        cv2.putText(frame, hud, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)  # 노란 글자

        # (e) 완성된 프레임을 결과 영상에 한 장 기록
        writer.write(frame)
        frame_idx += 1
        # 30프레임마다 진행률 출력(너무 자주 찍으면 지저분하므로)
        if frame_idx % 30 == 0:
            print(f"  처리중... {frame_idx}/{total_frames} 프레임, 누적 인원 {len(full_paths)}명")

    writer.release()                      # 녹화 종료(파일을 확실히 저장)
    print(f"[INFO] 결과 영상 저장: {out_video_path}")

    # ------------------------------------------------------------------ #
    #  [3-9] 모아둔 기록을 표(DataFrame)로 만들어 CSV로 저장
    #  - encoding='utf-8-sig': 엑셀에서 한글이 깨지지 않도록 하는 설정
    # ------------------------------------------------------------------ #
    df = pd.DataFrame(records)            # 리스트 → 표 형태로 변환
    raw_csv = os.path.join(outdir, "tracks_raw.csv")
    df.to_csv(raw_csv, index=False, encoding="utf-8-sig")
    print(f"[INFO] 원시기록 저장: {raw_csv}  ({len(df)} rows)")

    # 서로 다른 ID의 개수 = 총 유동인구(영상에 등장한 실제 사람 수)
    total_unique = df["id"].nunique() if not df.empty else 0

    # ------------------------------------------------------------------ #
    #  [3-10] 시간 구간별 집계
    #  - groupby('interval_idx'): 같은 시간구간끼리 묶어서 계산
    #  - unique_people : 그 구간에 나타난 '서로 다른 사람 수'(중복 제거)
    #  - detections    : 그 구간의 '탐지 누적 수'(연인원 개념, 같은 사람도 매 프레임 셈)
    #  - avg_onscreen  : 그 구간 동안 '화면에 동시에 보인 평균 인원'
    # ------------------------------------------------------------------ #
    interval_rows = []
    if not df.empty:
        for iv, g in df.groupby("interval_idx"):
            sec0 = iv * args.interval                          # 이 구간 시작 초
            sec1 = sec0 + args.interval                        # 이 구간 끝 초
            t0 = (start_time + timedelta(seconds=sec0)).strftime("%H:%M:%S")  # 시작 시각 문자열
            t1 = (start_time + timedelta(seconds=sec1)).strftime("%H:%M:%S")  # 끝 시각 문자열
            interval_rows.append(
                {
                    "interval_idx": int(iv),
                    "start": t0,
                    "end": t1,
                    "unique_people": g["id"].nunique(),                  # 고유 인원
                    "detections": len(g),                                # 탐지 누적(연인원)
                    # 평균 동시 인원 = 탐지 누적 ÷ 그 구간에 실제 등장한 프레임 수
                    "avg_onscreen": round(len(g) / max(1, g["frame"].nunique()), 2),
                }
            )
    counts_df = pd.DataFrame(interval_rows)
    counts_csv = os.path.join(outdir, "counts_by_interval.csv")
    counts_df.to_csv(counts_csv, index=False, encoding="utf-8-sig")
    print(f"[INFO] 구간집계 저장: {counts_csv}")

    # ------------------------------------------------------------------ #
    #  [3-11] 모든 사람의 이동경로를 한 장의 그림으로 (trajectories.png)
    #  - 배경: 영상 첫 프레임 / 그 위에 각 ID의 경로 선을 색깔별로 겹쳐 그림
    #  - 동그라미(o) = 출발점, 네모(s) = 도착점
    # ------------------------------------------------------------------ #
    fig, ax = plt.subplots(figsize=(16, 9))   # 16:9 비율의 큰 도화지 준비
    if first_frame is not None:
        # OpenCV는 BGR, matplotlib은 RGB 순서라 색 순서를 바꿔서 배경으로 깔아줌
        ax.imshow(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB))
    for tid, path in full_paths.items():
        if len(path) < 2:                     # 좌표가 1개뿐이면 '선'을 못 그리므로 건너뜀
            continue
        xs = [p[0] for p in path]             # 경로의 x좌표들만 모음
        ys = [p[1] for p in path]             # 경로의 y좌표들만 모음
        c = np.array(color_for(tid)[::-1]) / 255.0   # BGR→RGB로 뒤집고 0~1 범위로 정규화
        ax.plot(xs, ys, "-", color=c, linewidth=1.5, alpha=0.8)  # 경로 선
        ax.plot(xs[0], ys[0], "o", color=c, markersize=5)        # 출발점(동그라미)
        ax.plot(xs[-1], ys[-1], "s", color=c, markersize=5)      # 도착점(네모)
    ax.set_title(f"People Trajectories  (total unique = {total_unique})")
    ax.set_xlim(0, width)                     # 가로 범위를 영상 크기에 맞춤
    ax.set_ylim(height, 0)                    # 세로는 위가 0(이미지 좌표계라 뒤집어줌)
    ax.axis("off")                            # 축 눈금 숨기기(사진처럼 보이게)
    traj_png = os.path.join(outdir, "trajectories.png")
    fig.savefig(traj_png, dpi=120, bbox_inches="tight")
    plt.close(fig)                            # 도화지 닫기(메모리 정리)
    print(f"[INFO] 경로이미지 저장: {traj_png}")

    # ------------------------------------------------------------------ #
    #  [3-12] 시간 구간별 인원을 막대그래프로 (counts_by_interval.png)
    # ------------------------------------------------------------------ #
    if not counts_df.empty:
        fig2, ax2 = plt.subplots(figsize=(12, 5))
        ax2.bar(counts_df["start"], counts_df["unique_people"], color="steelblue")
        ax2.set_xlabel("time interval (start)")
        ax2.set_ylabel("unique people")
        ax2.set_title(f"People count per {args.interval}s interval")
        plt.xticks(rotation=45, ha="right")   # x축 글자가 겹치지 않게 45도 기울임
        plt.tight_layout()                    # 글자가 잘리지 않도록 여백 자동 조정
        bar_png = os.path.join(outdir, "counts_by_interval.png")
        fig2.savefig(bar_png, dpi=120)
        plt.close(fig2)
        print(f"[INFO] 구간그래프 저장: {bar_png}")

    # ------------------------------------------------------------------ #
    #  [3-13] 사람이 읽기 좋은 요약 리포트(summary.txt) 만들기
    # ------------------------------------------------------------------ #
    duration = total_frames / fps             # 영상 전체 길이(초)
    lines = [
        "===== 유동인구 분석 요약 =====",
        f"영상         : {os.path.basename(video_path)}",
        f"촬영 시작    : {start_time:%Y-%m-%d %H:%M:%S}",
        f"길이         : {duration:.1f}초 ({total_frames} frames @ {fps:.1f}fps)",
        f"총 유동인구  : {total_unique} 명 (고유 ID 기준)",
        f"집계 구간    : {args.interval}초",
        "",
        "[ 시간 구간별 인원 ]",
    ]
    for _, r in counts_df.iterrows():         # 집계표를 한 줄씩 글로 풀어 적음
        lines.append(
            f"  {r['start']} ~ {r['end']} : 고유 {int(r['unique_people'])}명, "
            f"평균 동시 {r['avg_onscreen']}명"
        )
    summary = "\n".join(lines)                # 리스트를 줄바꿈으로 이어 하나의 글로
    with open(os.path.join(outdir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)
    print("\n" + summary)                     # 터미널에도 그대로 출력
    print(f"\n[완료] 모든 결과가 '{outdir}' 폴더에 저장되었습니다.")


# ----------------------------------------------------------------------------
#  [4] 이 파일을 'python people_counter.py' 로 직접 실행했을 때만 main()을 호출
#  - 다른 파일에서 import 할 때는 자동 실행되지 않도록 막아주는 표준 관용구입니다.
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    main()
