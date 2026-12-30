# -*- coding: utf-8 -*-
"""합성 한국어 공모전·대외활동 공고 데이터셋 생성기.

- 완전히 합성된 문장·조직·연락처만 사용한다(실제 개인정보 없음, example.com / 가상 전화번호).
- 같은 seed면 항상 같은 train/test 분할이 나온다.
- 노트북에도 같은 코드가 그대로 들어가므로 Kaggle 안에서도 동일하게 생성된다.

정답 계산 규칙(지원자 프로필은 시스템 프롬프트에 고정: 만 20세, 대학 1학년 재학생, 서울 거주, 온라인만 참여):
  대상        : 대학생/청소년/청년/일반인/누구나/지역주민 중 하나라도 있으면 통과.
                고등학생·중학생·대학원생·소상공인·기업 전용이거나 졸업예정자·휴학생·석사 이상·고학년·경력자 제한이면 '대상' 사유.
  연령        : 만 20세가 포함되지 않는 나이 제한이면 '연령' 사유.
  지역        : 서울특별시 거주 이외의 지역 제한이면 '지역' 사유.
  오프라인필수 : 온라인전용이 false이면 '오프라인필수' 사유.
  마감        : 마감일이 기준일 2026-12-30보다 이전이면 '마감' 사유.
  지원가능     : 사유가 하나도 없을 때만 true.
"""

import datetime
import json
import random

BASE_DATE = datetime.date(2026, 12, 30)

SYSTEM_PROMPT = """한국어 공모전·대외활동 공고문에서 핵심 정보를 추출해 JSON 객체 하나만 출력하라. 코드블록·설명·인사말 없이 JSON만 출력한다.

[스키마]
{"공고명":"","대상":[],"마감일":"","제출형식":[],"온라인전용":true,"지원가능":true,"지원불가사유":[]}

[규칙]
1. 공고명: 제목으로 적힌 행사명 그대로.
2. 대상: 아래 목록의 단어만 배열로. "대학(원)생"→["대학생","대학원생"], 성인·일반 시민→"일반인", 제한 없음→"누구나", 지역 거주 제한이 있으면 "지역주민"을 함께 적는다.
   목록: 대학생, 대학원생, 고등학생, 중학생, 청소년, 청년, 일반인, 지역주민, 소상공인, 기업, 누구나
3. 마감일: 접수 마감일만 "YYYY-MM-DD"로(시각·요일 생략). 발표일·행사일이 아니다. 마감이 없으면 null.
4. 제출형식: 파일 형식을 아래 목록 값으로 배열에 모두 적는다. hwp→HWP, hwpx→HWPX, docx→DOCX, ppt/pptx→PPTX, pdf→PDF, 영상 링크→영상링크, 사진·그림 파일→이미지.
5. 온라인전용: 제출·심사·발표·시상식까지 전부 비대면이면 true, 오프라인 참석이 하나라도 필수면 false. 온라인 생중계만 있고 현장 참석이 선택·불필요이면 true.
6. 지원자: 만 20세, 4년제 대학교 1학년 재학생, 서울특별시 거주자, 오프라인 참석 불가(온라인만 참여). 기준일 2026-12-30. 우대·가점 조건은 자격 제한이 아니다.
7. 지원가능: 대상·연령·지역 자격을 모두 만족하고 온라인전용이 true이며 마감일이 2026-12-30 이후(당일 포함) 또는 null이면 true.
8. 지원불가사유: 해당하는 사유를 아래 목록 값으로 모두 배열에 적는다(지원가능이 true면 []).
   목록: 대상, 연령, 지역, 오프라인필수, 마감
   대상=자격 미달(고등학생·중학생·대학원생·소상공인·기업 전용, 졸업예정자·휴학생·석사 이상·고학년·경력자 제한), 연령=나이 제한이 만 20세를 제외, 지역=서울 거주자가 아닌 사람으로 제한(예: 부산광역시 거주자), 오프라인필수=온라인전용이 false, 마감=마감일이 2026-12-30 이전"""

TARGET_OPTIONS = [
    (["대학생"], ["전국의 대학생", "국내 4년제 대학교 대학생", "전국 대학교에 재학 중인 대학생"]),
    (["대학원생"], ["전국의 대학원생", "국내 대학원 재학생(대학원생)"]),
    (["대학생", "대학원생"], ["전국의 대학(원)생", "국내 대학·대학원생"]),
    (["고등학생"], ["전국의 고등학생", "국내 고등학교에 재학 중인 고등학생"]),
    (["중학생"], ["전국의 중학생"]),
    (["청소년"], ["청소년", "전국의 청소년"]),
    (["청년"], ["청년", "대한민국 청년"]),
    (["일반인"], ["성인 일반인", "성인 남녀 일반인"]),
    (["소상공인"], ["소상공인", "중소 소상공인"]),
    (["기업"], ["중소기업 및 스타트업 기업", "법인 기업"]),
    (["누구나"], ["누구나 지원 가능(제한 없음)", "지역·연령 제한 없이 누구나"]),
    (["지역주민"], ["지역주민"]),
    (["대학생", "일반인"], ["대학생 및 일반인"]),
    (["대학생", "청년"], ["대학생 또는 청년"]),
]
ELIGIBLE_TARGETS = {"대학생", "청소년", "청년", "일반인", "누구나", "지역주민"}
EXCLUDED_TARGET_OPTIONS = [
    (["고등학생"], ["전국의 고등학생", "국내 고등학교에 재학 중인 고등학생"]),
    (["중학생"], ["전국의 중학생"]),
    (["대학원생"], ["전국의 대학원생", "국내 대학원 재학생(대학원생)"]),
    (["소상공인"], ["소상공인", "중소 소상공인"]),
    (["기업"], ["중소기업 및 스타트업 기업", "법인 기업"]),
]

AGE_OPTIONS_OK = [
    {"texts": ["만 19~24세", "만 19세 이상 24세 이하"], "lo": 19, "hi": 24},
    {"texts": ["만 18~29세", "만 18세 이상 29세 이하"], "lo": 18, "hi": 29},
    {"texts": ["만 19세 이상"], "lo": 19, "hi": None},
    {"texts": ["만 39세 이하"], "lo": None, "hi": 39},
    {"texts": ["만 20세 이상 34세 이하"], "lo": 20, "hi": 34},
]
AGE_OPTIONS_FAIL = [
    {"texts": ["만 25~39세", "만 25세 이상 39세 이하"], "lo": 25, "hi": 39},
    {"texts": ["만 25세 이상"], "lo": 25, "hi": None},
    {"texts": ["만 17~19세", "만 17세 이상 19세 이하"], "lo": 17, "hi": 19, "for": "청소년"},
    {"texts": ["만 15~19세", "만 15세 이상 19세 이하"], "lo": 15, "hi": 19, "for": "청소년"},
]

REGIONS_OTHER = ["부산광역시", "대구광역시", "인천광역시", "광주광역시", "대전광역시", "울산광역시",
                 "경기도", "강원특별자치도", "충청북도", "전라남도", "경상북도", "제주특별자치도"]

EXTRA_FAIL = [
    "2027년 2월 졸업예정자만 지원 가능",
    "휴학생만 지원 가능",
    "석사 이상 학위 소지자만 지원 가능",
    "4학년(졸업반)만 지원 가능",
    "관련 분야 경력 3년 이상인 자만 지원 가능",
]
EXTRA_OK = [
    "재학생만 지원 가능(휴학생 제외)",
    "개인 또는 팀(3인 이내) 참여 가능",
]
NOTES = [
    "관련 전공자 우대",
    "경력자 우대",
    "팀(3인 이내) 또는 개인 참여 가능",
    "1인 1작품 출품 가능",
    "이전 참가 경험자 우대",
]

HOSTS = ["푸른누리재단", "미래나눔재단", "한빛문화협회", "새싹청년센터", "다온교육재단",
         "가온환경공단", "늘봄지역혁신센터", "청솔디자인협회", "아라해양재단", "온새미사회혁신센터"]
THEMES = ["지역 문제 해결", "탄소중립 실천", "청년 일자리", "도시 재생", "농촌 활성화", "인공지능 윤리",
          "디지털 포용", "환경 보호", "역사 문화", "관광 활성화", "국민 건강 증진", "사회 혁신",
          "미래 교육", "문화 다양성", "재난 안전", "소상공인 지원", "자원 순환", "물 절약", "생명 존중",
          "교통 안전", "기후 변화 대응", "스마트시티", "반려동물 복지", "식량 안보", "해양 보전"]
KINDS = ["공모전", "경진대회", "아이디어 공모전", "대외활동 프로그램", "서포터즈", "해커톤",
         "콘텐츠 공모전", "논문 공모전", "기획 공모전", "캠페인", "영상 공모전", "에세이 공모전",
         "디자인 공모전", "데이터 분석 경진대회", "정책 제안 공모전"]
PREFIXES = ["푸른누리", "미래나눔", "한빛", "새싹", "다온", "가온", "늘봄", "청솔", "아라", "온새미"]
PURPOSES = ["우수 아이디어를 발굴·확산하고자", "참신한 제안을 모집하고자", "사회적 가치를 높이고자",
            "청년의 참여를 독려하고자", "지역 사회의 변화를 이끌고자"]
SLOGANS = ["함께 만드는 내일", "작은 실천, 큰 변화", "우리의 도시를 바꾸다", "지금, 시작하세요", "빛나는 아이디어"]
WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]

FORMAT_PHRASES = {
    "PDF": ["PDF 파일", "PDF"],
    "HWP": ["한글 파일(.hwp)", "한글(.hwp) 파일"],
    "HWPX": ["한글 파일(.hwpx)", "한글(.hwpx) 파일"],
    "DOCX": ["워드 파일(.docx)", "워드(.docx) 파일"],
    "PPTX": ["발표자료(.pptx)", "PPT 파일(.pptx)"],
    "영상링크": ["영상 링크(유튜브)", "3분 이내 영상(유튜브 링크)"],
    "이미지": ["이미지 파일(jpg, png)", "작품 사진(jpg, png)"],
}
FORMAT_DOCS = {
    "PDF": "참가신청서",
    "HWP": "신청서",
    "HWPX": "신청서",
    "DOCX": "신청서",
    "PPTX": "발표자료",
    "영상링크": "홍보 영상",
    "이미지": "작품 포스터",
}
FORMAT_WEIGHTS = [("PDF", 30), ("HWPX", 10), ("HWP", 7), ("DOCX", 7), ("PPTX", 4),
                  ("영상링크", 9), ("이미지", 4), ("PDF+PPTX", 5), ("PDF+HWPX", 5),
                  ("PDF+영상링크", 5), ("PDF+HWP+이미지", 3), ("PDF+DOCX", 3),
                  ("PDF+HWPX+영상링크", 3), ("HWPX+PPTX", 2), ("PDF+이미지", 3)]


def _weekday(d):
    return WEEKDAYS[d.weekday()]


def _pick_target(rng, allow_excluded=False, allow_nuguna=True):
    if allow_excluded:
        tb, phrases = rng.choice(EXCLUDED_TARGET_OPTIONS)
        return list(tb), rng.choice(phrases)
    opts = [o for o in TARGET_OPTIONS if set(o[0]) & ELIGIBLE_TARGETS]
    if not allow_nuguna:
        opts = [o for o in opts if "누구나" not in o[0]]
    tb, phrases = rng.choice(opts)
    return list(tb), rng.choice(phrases)


def _sample_deadline(rng, mode):
    if mode == "none":
        return None
    if mode == "future":
        return BASE_DATE + datetime.timedelta(days=rng.randint(1, 75))
    return BASE_DATE - datetime.timedelta(days=rng.randint(1, 45))


def _deadline_sentence(rng, d, mode):
    if mode == "none":
        return rng.choice(["상시 접수(마감 없음)", "별도 마감 없이 상시 모집", "예산 소진 시까지 상시 접수"])
    y, m, dd, wd = d.year, d.month, d.day, _weekday(d)
    style = rng.choice(["ymd_wd", "ymd_wd", "dot", "dash", "ymd", "range"])
    if style == "ymd_wd":
        return f"{y}년 {m}월 {dd}일({wd}) {rng.choice(['18:00', '17:00', '23:59'])}까지"
    if style == "dot":
        return f"{y}.{m}.{dd} ({wd}) {rng.choice(['18', '17'])}시 마감"
    if style == "dash":
        return f"{y}-{m:02d}-{dd:02d} 23:59 마감"
    if style == "ymd":
        return f"{y}년 {m}월 {dd}일까지"
    start = d - datetime.timedelta(days=rng.randint(10, 20))
    return (f"{start.year}년 {start.month}월 {start.day}일({_weekday(start)}) ~ "
            f"{y}년 {m}월 {dd}일({wd}) {rng.choice(['18:00', '17:00'])}까지")


def _sample_formats(rng):
    key = rng.choices([k for k, _ in FORMAT_WEIGHTS], weights=[w for _, w in FORMAT_WEIGHTS], k=1)[0]
    formats = key.split("+")
    rng.shuffle(formats)
    return formats


def _submit_details(rng, formats):
    phs = [rng.choice(FORMAT_PHRASES[f]) for f in formats]
    docs = [FORMAT_DOCS[f] for f in formats]
    if len(formats) == 1:
        f = formats[0]
        if f == "영상링크":
            return rng.choice([
                f"홍보 영상을 3분 이내로 제작해 {phs[0]}로 제출",
                f"영상은 {phs[0]}로 제출",
            ])
        if f == "이미지":
            return rng.choice([f"작품 포스터를 {phs[0]}로 제출", f"{phs[0]} 형식으로 제출"])
        return rng.choice([
            f"{docs[0]}를 {phs[0]}로 제출",
            f"모든 서류를 {phs[0]} 형식으로 제출",
            f"{docs[0]}는 {phs[0]} 형식으로 제출",
        ])
    pairs = [f"{d}는 {p}" for d, p in zip(docs, phs)]
    return rng.choice([", ".join(pairs) + "로 각각 제출", ", ".join(pairs) + " 제출"])


def _sample_online(rng, online_only):
    if online_only:
        return rng.choice([
            "모든 과정(접수·심사·발표)이 온라인으로 진행되며 오프라인 행사는 없습니다.",
            "비대면(온라인)으로만 진행하며, 시상식은 온라인 생중계로 참석은 선택입니다.",
            "100% 온라인으로 진행합니다. 오프라인 발표회·시상식은 없습니다.",
            "온라인 제출과 온라인 심사로 진행되며, 시상식은 온라인 생중계만 합니다(현장 참석 불필요).",
            "전 과정 비대면 진행이며 오프라인 참석은 전혀 필요하지 않습니다.",
        ])
    return rng.choice([
        "최종 발표회는 서울에서 오프라인으로 진행되며 참석이 필수입니다.",
        "온라인 예선 후 본선은 오프라인 현장 발표(참석 필수)로 진행됩니다.",
        "시상식이 오프라인으로 열리며 수상자는 참석해야 합니다.",
        "심사는 온라인으로 하되, 오프라인 시상식 참석은 필수입니다.",
        "최종 결과 발표 및 시상식에 오프라인 참석이 필수입니다.",
        "프로그램은 온라인으로 진행되나 오프라인 워크숍 1회 참석이 필수입니다.",
    ])


def _sample_award(rng):
    return rng.choice([
        "총상금 500만 원(대상 1팀 300만 원, 최우수상 2팀 각 100만 원)",
        "대상 200만 원, 우수상 2팀 각 50만 원",
        "수상자에게 상장 및 상금 100만 원 지급",
        "대상 1명 100만 원, 최우수상 3명 각 30만 원",
        "총상금 300만 원 및 수료증",
        "상장과 상금 50만 원(우수작 3점)",
    ])


def _announce_date(rng, deadline):
    if deadline is not None:
        base = deadline if deadline >= BASE_DATE else deadline
        d = base + datetime.timedelta(days=rng.randint(4, 25))
    else:
        d = BASE_DATE + datetime.timedelta(days=rng.randint(20, 45))
    return rng.choice([f"{d.year}년 {d.month}월 {d.day}일", f"{d.year}.{d.month}.{d.day}"])


def _make_name(rng, used):
    for _ in range(1000):
        theme = rng.choice(THEMES)
        kind = rng.choice(KINDS)
        style = rng.choice(["A", "A", "B", "C", "E", "F"])
        n = rng.randint(1, 30)
        pref = rng.choice(PREFIXES)
        if style == "A":
            name = f"제{n}회 {theme} {kind}"
        elif style == "B":
            name = f"2027년 {theme} {kind}"
        elif style == "C":
            name = f"{pref} {theme} {kind}"
        elif style == "E":
            name = f"{n}회 {pref} {theme} {kind}"
        else:
            name = f"제{n}회 전국 {theme} {kind}"
        if name not in used:
            used.add(name)
            return name
    raise RuntimeError("name pool exhausted")


def _make_item(rng, scenario, used_names):
    # ---- 시나리오별 조건 ----
    target_fail = False
    age_mode = "ok_or_none"     # ok | fail | ok_or_none | none
    region_mode = "seoul_or_none"  # seoul_or_none | other
    offline = (scenario == "offline_fail")
    deadline_mode = "future"
    extra_fail = (scenario == "extra_fail")
    extra_ok_prob = 0.25

    if scenario == "multi_fail":
        pool = ["target_fail", "age_fail", "region_fail", "offline_fail", "deadline_fail"]
        picks = set(rng.sample(pool, k=rng.choice([2, 2, 3])))
        if "target_fail" in picks and "age_fail" in picks:
            picks.discard("age_fail")
            rest = [p for p in pool if p not in picks and p != "age_fail"]
            picks.add(rng.choice(rest))
        target_fail = "target_fail" in picks
        age_mode = "ok_or_none" if "age_fail" not in picks else "fail"
        region_mode = "other" if "region_fail" in picks else "seoul_or_none"
        offline = "offline_fail" in picks
        deadline_mode = "past" if "deadline_fail" in picks else "future"
        extra_ok_prob = 0.15
    elif scenario == "target_fail":
        target_fail = True
    elif scenario == "age_fail":
        age_mode = "fail"
    elif scenario == "region_fail":
        region_mode = "other"
    elif scenario == "deadline_fail":
        deadline_mode = "past"
    elif scenario == "null_deadline":
        deadline_mode = "none"
    elif scenario == "tricky_online_true":
        offline = False
    elif scenario == "clean_eligible":
        pass
    elif scenario in ("offline_fail", "extra_fail"):
        pass
    else:
        raise ValueError(scenario)

    targets_base, target_phrase = _pick_target(rng, allow_excluded=target_fail,
                                               allow_nuguna=(region_mode != "other"))
    has_region_target = "지역주민" in targets_base
    has_any = "누구나" in targets_base

    if has_any:
        region = None
    elif region_mode == "other":
        region = "other"
    elif has_region_target:
        region = "서울특별시"
    else:
        region = rng.choice([None, None, "서울특별시"])

    # 지역 제한이 있으면 대상에 '지역주민'을 함께 적는다.
    targets = list(targets_base)
    if region is not None and "지역주민" not in targets and "누구나" not in targets:
        targets.append("지역주민")

    age = None
    excluded_target = not (set(targets_base) & ELIGIBLE_TARGETS)
    if not excluded_target:  # 고등학생·중학생 등 대상 미달 공고에는 나이 조건을 붙이지 않는다
        if age_mode == "fail":
            if "청소년" in targets_base:
                pool = [a for a in AGE_OPTIONS_FAIL if a.get("for") == "청소년"]
            else:
                pool = [a for a in AGE_OPTIONS_FAIL if "for" not in a]
            age = rng.choice(pool)
        elif age_mode == "ok_or_none":
            if rng.random() < 0.5:
                pool = AGE_OPTIONS_OK
                if "청소년" in targets_base:
                    pool = [a for a in AGE_OPTIONS_OK if a["lo"] is not None and 20 >= a["lo"] and a["hi"] is not None and a["hi"] <= 24]
                elif "청년" in targets_base:
                    pool = [a for a in AGE_OPTIONS_OK if a["lo"] in (18, 19)]
                age = rng.choice(pool)

    extra_text = None
    if extra_fail:
        extra_text = rng.choice(EXTRA_FAIL)
    elif rng.random() < extra_ok_prob:
        extra_text = rng.choice(EXTRA_OK)

    note = rng.choice(NOTES) if rng.random() < 0.28 else None
    deadline = _sample_deadline(rng, deadline_mode)

    # ---- 문장 구성 ----
    age_text = rng.choice(age["texts"]) if age else None
    if has_any:
        target_with_age = "누구나 지원 가능(제한 없음)" if age_text is None else f"누구나 지원 가능(제한 없음, {age_text})"
    else:
        target_with_age = target_phrase if age_text is None else f"{target_phrase}({age_text})"

    region_text = None
    if region == "서울특별시":
        region_text = rng.choice(["서울특별시 거주자", "서울시에 주민등록이 되어 있는 사람", "서울특별시에 주소를 둔 사람"])
    elif region == "other":
        reg = rng.choice(REGIONS_OTHER)
        region_text = rng.choice([f"{reg} 거주자", f"{reg}에 주소지가 등록된 사람", f"{reg}에 거주하는 사람"])

    if region_text:
        target_sentence = f"{target_with_age} 중 {region_text}"
    else:
        target_sentence = target_with_age
    if extra_text:
        target_sentence += f", {extra_text}"

    deadline_sentence = _deadline_sentence(rng, deadline, deadline_mode)
    formats = _sample_formats(rng)
    submit_details = _submit_details(rng, formats)
    online_only = not offline
    online_sentence = _sample_online(rng, online_only)
    award_sentence = _sample_award(rng)
    announce_date = _announce_date(rng, deadline)
    announce_sentence = rng.choice([
        f"결과 발표: {announce_date} 예정(홈페이지 공지)",
        f"발표 및 시상: {announce_date}",
        f"결과 발표는 {announce_date}에 진행됩니다.",
    ])
    contact = rng.choice([
        "02-555-0100 / contest@example.com",
        "031-555-0200(평일 10~17시) / apply@example.com",
        "064-555-0300 / info@example.com",
    ])
    pub_date = f"2026년 12월 {rng.randint(1, 29)}일"

    # ---- 정답 계산 ----
    reasons = []
    if not (set(targets_base) & ELIGIBLE_TARGETS) or (extra_text in EXTRA_FAIL):
        reasons.append("대상")
    if age is not None:
        lo, hi = age["lo"], age["hi"]
        ok = (lo is None or 20 >= lo) and (hi is None or 20 <= hi)
        if not ok:
            reasons.append("연령")
    if region not in (None, "서울특별시"):
        reasons.append("지역")
    if not online_only:
        reasons.append("오프라인필수")
    if deadline is not None and deadline < BASE_DATE:
        reasons.append("마감")
    eligible = len(reasons) == 0

    name = _make_name(rng, used_names)
    answer = {
        "공고명": name,
        "대상": targets,
        "마감일": deadline.strftime("%Y-%m-%d") if deadline else None,
        "제출형식": formats,
        "온라인전용": bool(online_only),
        "지원가능": bool(eligible),
        "지원불가사유": reasons,
    }

    # ---- 공고문 텍스트 ----
    host = rng.choice(HOSTS)
    purpose = rng.choice(PURPOSES)
    layout = rng.choice(["bullet1", "bullet1", "bullet2", "bullet2", "prose", "mixed"])
    slogan = rng.choice(SLOGANS) if rng.random() < 0.2 else None
    slogan_line = f"\n※ 슬로건: 「{slogan}」" if slogan else ""
    note_line = f"\n※ 우대 사항: {note}" if note else ""
    submit_full = f"제출 서류: {submit_details}."
    if layout == "bullet1":
        body = (
            f"[공고문]\n제목: {name}\n\n"
            f"{host}에서 {purpose} 아래와 같이 「{name}」 참가자를 모집합니다.{slogan_line}\n\n"
            f"□ 모집 대상: {target_sentence}\n"
            f"□ 접수 기간: {deadline_sentence}\n"
            f"□ 제출 형식: {submit_details}\n"
            f"□ 진행 방식: {online_sentence}\n"
            f"□ 시상 내역: {award_sentence}\n"
            f"□ 결과 발표: {announce_date}\n"
            f"□ 문의: {contact}{note_line}\n"
        )
    elif layout == "bullet2":
        body = (
            f"{host} 공고 제2026-{rng.randint(1, 300):03d}호 (공고일: {pub_date})\n\n"
            f"「{name}」 참가자 모집 공고\n\n"
            f"- 지원 자격: {target_sentence}\n"
            f"- 접수 마감: {deadline_sentence}\n"
            f"- 제출 서류 및 형식: {submit_details}\n"
            f"- 운영 방식: {online_sentence}\n"
            f"- 시상: {award_sentence}\n"
            f"- 발표: {announce_date}\n"
            f"- 문의처: {contact}{note_line}{slogan_line}\n"
        )
    elif layout == "prose":
        slogan_sentence = f" 슬로건은 「{slogan}」입니다." if slogan else ""
        body = (
            f"{host}에서 「{name}」 참가자를 모집합니다.{slogan_sentence}\n"
            f"지원 자격은 다음과 같습니다. {target_sentence}.\n"
            f"접수는 {deadline_sentence}입니다. {submit_full} "
            f"{online_sentence} 결과 발표는 {announce_date}이며, 시상 내역은 {award_sentence}. 문의: {contact}.{note_line}\n"
        )
    else:
        body = (
            f"◆ {name} 참가자 모집 ◆\n\n"
            f"1. 주최: {host}\n"
            f"2. 모집 대상\n   {target_sentence}\n"
            f"3. 접수 기간\n   {deadline_sentence}\n"
            f"4. 제출 형식\n   {submit_details}\n"
            f"5. 진행 방식\n   {online_sentence}\n"
            f"6. 시상 및 발표\n   {award_sentence} / {announce_sentence}\n"
            f"7. 문의\n   {contact}{note_line}{slogan_line}\n"
        )

    return {
        "scenario": scenario,
        "prompt": body.strip(),
        "answer": answer,
        "meta": {
            "targets_base": targets_base,
            "region": region,
            "age": age_text,
            "extra": extra_text,
            "deadline_mode": deadline_mode,
            "layout": layout,
        },
    }


TRAIN_PLAN = [
    ("clean_eligible", 20), ("offline_fail", 14), ("target_fail", 12), ("extra_fail", 8),
    ("age_fail", 10), ("region_fail", 9), ("deadline_fail", 7), ("multi_fail", 8),
    ("tricky_online_true", 9), ("null_deadline", 5),
]
TEST_PLAN = [
    ("clean_eligible", 6), ("offline_fail", 4), ("target_fail", 3), ("extra_fail", 2),
    ("age_fail", 3), ("region_fail", 3), ("deadline_fail", 2), ("multi_fail", 2),
    ("tricky_online_true", 3), ("null_deadline", 3),
]


def build_dataset(seed=42):
    rng = random.Random(seed)
    used = set()
    items = []
    for split, plan in (("train", TRAIN_PLAN), ("test", TEST_PLAN)):
        for scenario, n in plan:
            for _ in range(n):
                item = _make_item(rng, scenario, used)
                item["split"] = split
                items.append(item)
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["id"] = f"kr-contest-{i:04d}"
    return items


def validate(items):
    errs = []
    for it in items:
        a = it["answer"]
        if set(a) != {"공고명", "대상", "마감일", "제출형식", "온라인전용", "지원가능", "지원불가사유"}:
            errs.append((it["id"], "keys"))
        if not isinstance(a["지원가능"], bool) or not isinstance(a["온라인전용"], bool):
            errs.append((it["id"], "bool type"))
        if a["지원가능"] != (len(a["지원불가사유"]) == 0):
            errs.append((it["id"], "eligible/reason mismatch"))
        if a["공고명"] not in it["prompt"]:
            errs.append((it["id"], "name not in prompt"))
        if a["마감일"] is not None:
            y, m, d = map(int, a["마감일"].split("-"))
            datetime.date(y, m, d)
        for r in a["지원불가사유"]:
            if r not in ["대상", "연령", "지역", "오프라인필수", "마감"]:
                errs.append((it["id"], "bad reason " + r))
        # 시나리오 이름과 실제 사유가 어긋나지 않는지
        sc = it["scenario"]
        rs = set(a["지원불가사유"])
        if sc == "clean_eligible" or sc == "tricky_online_true" or sc == "null_deadline":
            if rs:
                errs.append((it["id"], f"{sc} has reasons {rs}"))
        if sc == "offline_fail" and "오프라인필수" not in rs:
            errs.append((it["id"], "offline_fail missing reason"))
        if sc == "target_fail" and "대상" not in rs:
            errs.append((it["id"], "target_fail missing reason"))
        if sc == "extra_fail" and "대상" not in rs:
            errs.append((it["id"], "extra_fail missing reason"))
        if sc == "age_fail" and "연령" not in rs:
            errs.append((it["id"], "age_fail missing reason"))
        if sc == "region_fail" and "지역" not in rs:
            errs.append((it["id"], "region_fail missing reason"))
        if sc == "deadline_fail" and "마감" not in rs:
            errs.append((it["id"], "deadline_fail missing reason"))
    return errs


if __name__ == "__main__":
    items = build_dataset(42)
    errs = validate(items)
    print("items", len(items), "errors", len(errs), errs[:10])
    from collections import Counter
    for split in ("train", "test"):
        sub = [x for x in items if x["split"] == split]
        print("==", split, len(sub))
        print("  지원가능:", dict(Counter(x["answer"]["지원가능"] for x in sub)))
        print("  사유:", dict(Counter(r for x in sub for r in x["answer"]["지원불가사유"])))
        print("  사유개수:", dict(Counter(len(x["answer"]["지원불가사유"]) for x in sub)))
        print("  온라인전용:", dict(Counter(x["answer"]["온라인전용"] for x in sub)))
        print("  대상:", dict(Counter(t for x in sub for t in x["answer"]["대상"]).most_common()))
        print("  형식:", dict(Counter(t for x in sub for t in x["answer"]["제출형식"]).most_common()))
        print("  마감null:", sum(1 for x in sub if x["answer"]["마감일"] is None),
              " 마감과거:", sum(1 for x in sub if x["answer"]["마감일"] and x["answer"]["마감일"] < "2026-12-30"))
    print("\n=== 예시 ===")
    for it in [x for x in items if x["split"] == "train"][:3]:
        print(it["id"], it["scenario"])
        print(it["prompt"])
        print("->", json.dumps(it["answer"], ensure_ascii=False))
        print()
