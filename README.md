# Title (Please modify the title)
## Team

| ![최해혁](https://avatars.githubusercontent.com/u/156163982?v=4) | ![이재윤](https://avatars.githubusercontent.com/u/156163982?v=4) | ![박준영](https://avatars.githubusercontent.com/u/156163982?v=4) | ![이동건](https://avatars.githubusercontent.com/u/156163982?v=4) |
|:-------------------------------------------------------------:|:-------------------------------------------------------------:|:-------------------------------------------------------------:|:-------------------------------------------------------------:|
|            [최해혁](https://github.com/hyuk12)             |            [이재윤](https://github.com/LEEJY0126)             |            [박준영](https://github.com/juny79)             |            [이동건](https://github.com/dg5407)             |         
|                           팀장, 담당 역할                           |                             담당 역할                             |                             담당 역할                             |                             담당 역할                             |

## 0. Overview
### Environment
- Python 3.10+
- Jupyter Notebook
- GPU 서버 환경 (대회 제공)

### Requirements
- pandas
- numpy
- scikit-learn
- lightgbm
- xgboost
- matplotlib
- seaborn
- tqdm
- catboost
- optuna

## 1. Competiton Info

### Overview

서울시 아파트 실거래가를 예측하는 회귀 모델 개발 대회입니다. 국토교통부 아파트 실거래가 데이터와 서울시 지하철역/버스정류장 정보를 활용하여 정확한 부동산 가격 예측 모델을 구축하는 것이 목표입니다.

**주요 특징:**
- 대회 유형: Regression (회귀)
- 평가 지표: RMSE (Root Mean Squared Error)
- 예측 대상: 9,272개 아파트의 매매 실거래가
- 제공 데이터: 국토교통부 실거래가 데이터, 지하철역 정보, 버스정류장 정보

### Timeline

- 2025년 9월 1일 (월) 10:00 - 대회 시작
- 2025년 9월 3일 (수) 10:00 - 팀 병합 마감
- 2025년 9월 11일 (목) 19:00 - 최종 제출 마감
- 2025년 10월 30일 (목) 16:00 - GPU 서버 운영 종료

## 2. Components

### Directory

```
├── notebooks
│   ├── baseline
│   │   └── baseline_notebook.ipynb     # 베이스라인 코드
│   ├── donggun
│   │   └── donggun_analysis.ipynb      # 동건 팀원 노트북
│   ├── haehyuk
│   │   └── haehyuk_modeling.ipynb      # 해혁 팀원 노트북
│   ├── jaeyun
│   │   └── jaeyun_feature.ipynb        # 재윤 팀원 피처 노트북
│   ├── junyoung
│   │   └── junyoung_ensemble.ipynb     # 준영 팀원 노트북
│   └── requirements.txt                # 프로젝트 의존성 패키지 목록
├── output
│   ├── donggun
│   │   └── submission_donggun.csv      # 동건 팀원 제출 파일
│   ├── haehyuk
│   │   └── submission_haehyuk.csv      # 해혁 팀원 제출 파일
│   ├── jaeyun
│   │   └── submission_jaeyun.csv       # 재윤 팀원 제출 파일
│   └── junyoung
│       └── submission_junyoung.csv     # 준영 팀원 제출 파일
└── src
└── .gitkeep                        # 최종 통합 코드 저장 공간
```

## 3. Data descrption

### Dataset overview

대회에서 제공되는 데이터셋 설명:

1. **아파트 실거래가 데이터 (국토교통부)**
   - 아파트 위치 정보 (구, 동, 번지)
   - 아파트 정보 (면적, 건축연도, 층수 등)
   - 거래 정보 (거래일, 거래금액 등)

2. **지하철역 정보 (서울시)**
   - 지하철역 위치 및 노선 정보
   - 교통 접근성 관련 데이터

3. **버스정류장 정보 (서울시)**
   - 버스정류장 위치 정보
   - 대중교통 편의성 관련 데이터

4. **평가 데이터**
   - 예측해야 할 9,272개 아파트 정보

### EDA

**주요 발견사항:**

1. **지역별 가격 분포**
    - 강남 3구(강남, 서초, 송파)가 최고가 지역
    - 강북 주요지역(종로, 중구, 용산) 프리미엄 존재
    - 외곽지역(노원, 도봉, 강북 등) 상대적 저가
2. **면적별 특성**
    - 60㎡ 이하: 소형 아파트 (신혼부부, 1인 가구)
    - 60-85㎡: 중소형 아파트 (일반적인 가족 구성)
    - 85-135㎡: 중대형 아파트 (여유있는 가족)
    - 135㎡ 초과: 대형 아파트 (고소득층)
3. **건축년도 영향**
    - 신축 아파트(5년 이하): 프리미엄 존재
    - 구형 건물(30년 이상): 가격 하락 요인
    - 2000년대 건축 아파트가 안정적 가격대 형성
4. **교통 접근성**
    - 지하철역 500m 이내: 높은 프리미엄
    - 버스정류장 접근성도 가격에 유의미한 영향
    - 복합 교통시설 접근 시 추가 프리미엄

### Data Processing

1. **결측치 처리**
    - 수치형 변수: 중앙값으로 대체
    - 범주형 변수: 'NULL' 값으로 대체
2. **이상치 처리**
    - IQR 방법으로 극단적 이상치 탐지
    - 도메인 지식 기반 합리적 범위 설정
3. **피처 엔지니어링**
    - 교통시설 거리 기반 피처
    - 부동산 전문 파생 피처
    - 지역별 프리미엄 구분 피처
4. **인코딩**
    - 범주형 변수: Label Encoding
    - 고차원 범주형: Target Encoding 고려

## 4. Modeling

### Model descrition

**선택 모델: LightGBM**

LightGBM을 메인 모델로 선택한 이유:

- 테이블 형태 데이터에서 우수한 성능
- 빠른 학습 속도와 메모리 효율성
- 과적합 방지를 위한 다양한 정규화 옵션
- 피처 중요도 해석 가능
**하이퍼파라미터 설정**:
```jupyter
lgb.LGBMRegressor(
    n_estimators=5000,
    learning_rate=0.03,
    max_depth=10,
    num_leaves=50,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42
)
```

### Modeling Process

**1단계: 베이스라인 모델**

- 기본 피처로 LightGBM 학습
- 초기 RMSE: ~17,000

**2단계: 피처 엔지니어링**

- 교통시설 거리 기반 피처 추가
- 부동산 전문 피처 개발
- 지역별 특성 피처 생성

**3단계: 모델 최적화**

- 하이퍼파라미터 튜닝
- 정규화 파라미터 조정
- Early Stopping 적용

**4단계: 검증 전략**

- 시계열 기반 검증 (최근 3개월 홀드아웃)
- Cross-Validation으로 안정성 확인

## 5. Result

### Leader Board

- 최종 순위 2등
   - 공식 점수 : 12352.0521
   - 비공식 점수: 11515.6790
- 착각했던점으로는 최종점수 계산시 가장 낮은 점수의 csv파일이 자동 선택인줄 알았으나, 그렇지 않았었다.

### Performance Summary

**최종 성능:**

- 검증 RMSE: 목표 대비 개선 달성
- 이전 성능: 15638.5739
- 목표 성능: 미정
- 실제 달성: 검증 데이터 기준 유의미한 개선

**주요 개선사항:**

- 교통시설 피처로 지역 접근성 반영
- 부동산 전문 지식 기반 피처 개발
- 시계열 검증으로 실제 예측 상황 모사
- 정규화를 통한 과적합 방지

### Feature Importance

**상위 중요 피처:**

1. 전용면적 관련 피처들
2. 지역(시군구) 정보
3. 건축년도 및 건물나이
4. 교통시설 접근성 피처
5. 층수 관련 피처

### Presentation

- _Insert your presentaion file(pdf) link_

## etc

### Meeting Log

- 2025-09-05
  - 팀 개편으로 인한 앞으로 대회를 어떻게 할 것인가에 대한 회의
  - 회의 내용으로는 각자 학습을하고 우선 결과물을 제출하고 마지막에 취합하는 것으로 정함
  - 깃헙 레포 생성 및 팀 취합
- 2025-09-08
  - 멘토링 관련 질문과 현재 상황 공유를 위한 회의
  - 서로 얻은 인사이트를 공유하고 어떤식으로 만들어가면 될지 이야기
- [2025-09-09](https://docs.google.com/document/d/1H8GjRo4vmSlpNfwaNAU5treIyvvssfBnnjkH2FB7CNY/edit?tab=t.0)

### Key Insights

1. **교통 접근성이 핵심**: 지하철역과 버스정류장 거리가 가격에 큰 영향
2. **지역별 프리미엄**: 강남권, 강북 주요지역, 외곽지역 구분이 중요
3. **시계열 특성**: 부동산 시장의 시간적 변화 패턴 반영 필요
4. **복합 피처의 효과**: 단순 피처보다 도메인 지식 기반 복합 피처가 더 효과적

### Technical Challenges & Solutions

1. **교통시설 데이터 처리**
    - 문제: 대용량 좌표 데이터의 거리 계산
    - 해결: 테스트 범위 기반 필터링으로 계산량 최적화
2. **시계열 검증**
    - 문제: 일반적인 랜덤 분할의 한계
    - 해결: 계약년월 기준 시계열 분할 적용
3. **피처 스케일링**
    - 문제: 서로 다른 스케일의 피처들
    - 해결: LightGBM 특성상 별도 스케일링 불필요, 정규화로 해결

### Reference

- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [국토교통부 실거래가 공개시스템](http://rt.molit.go.kr/)
- [서울 열린데이터 광장](https://data.seoul.go.kr/)

---
**Last Updated**: 2025-09-11

**Team**: 최해혁, 이재윤, 박준영, 이동건

**Competition**: 서울시 아파트 실거래가 예측
