from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
GENDER_OPTIONS = ("Female", "Male")
WORKOUT_OPTIONS = ("Cardio", "HIIT", "Strength", "Yoga")


def prompt_int(label: str) -> int:
    while True:
        try:
            return int(input(f"{label}: ").strip())
        except ValueError:
            print("정수를 입력해 주세요.")


def prompt_float(label: str, positive: bool = False) -> float:
    while True:
        try:
            value = float(input(f"{label}: ").strip())
        except ValueError:
            print("숫자를 입력해 주세요.")
            continue

        if positive and value <= 0:
            print("0보다 큰 값을 입력해 주세요.")
            continue
        return value


def prompt_choice(label: str, options: tuple[str, ...]) -> str:
    option_by_lowercase = {option.lower(): option for option in options}
    while True:
        value = input(f"{label} ({', '.join(options)}): ").strip()
        choice = option_by_lowercase.get(value.lower())
        if choice is not None:
            return choice
        print(f"다음 중 하나를 입력해 주세요: {', '.join(options)}")


def main() -> None:
    model_path = BASE_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} 파일이 없습니다. 먼저 train.py를 실행해 모델을 생성해 주세요."
        )
    model = joblib.load(model_path)

    print("운동 정보를 입력해 주세요.")
    weight = prompt_float("체중 (kg)", positive=True)
    height = prompt_float("키 (m)", positive=True)

    exercise_info = {
        "Age": prompt_int("나이"),
        "Gender": prompt_choice("성별", GENDER_OPTIONS),
        "Weight (kg)": weight,
        "Height (m)": height,
        "Max_BPM": prompt_int("최대 심박수 (BPM)"),
        "Avg_BPM": prompt_int("평균 심박수 (BPM)"),
        "Resting_BPM": prompt_int("안정 시 심박수 (BPM)"),
        "Session_Duration (hours)": prompt_float("운동 시간 (시간)", positive=True),
        "Workout_Type": prompt_choice("운동 종류", WORKOUT_OPTIONS),
        "Fat_Percentage": prompt_float("체지방률 (%)"),
        "Water_Intake (liters)": prompt_float("수분 섭취량 (리터)"),
        "Workout_Frequency (days/week)": prompt_int("주당 운동 횟수"),
        "Experience_Level": prompt_int("운동 경험 수준"),
        "BMI": round(weight / height**2, 2),
    }

    prediction = model.predict(pd.DataFrame([exercise_info]))[0]
    print(f"예상 소모 칼로리: {prediction:.1f} kcal")


if __name__ == "__main__":
    main()