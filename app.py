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


def prompt_exercise_time() -> str:
    options = ("오전", "오후", "저녁", "직접 입력")
    exercise_time = prompt_choice("운동 시간대", options)
    if exercise_time == "직접 입력":
        while True:
            exercise_time = input("운동 시작 시각 (예: 18:30): ").strip()
            if exercise_time:
                return exercise_time
            print("운동 시작 시각을 입력해 주세요.")
    return exercise_time


def print_nutrition_guide(
    predicted_calories: float,
    weight_kg: float,
    duration_hours: float,
    exercise_time: str,
) -> None:
    print("\n운동 직전/직후 영양·수분 가이드")
    print(f"운동 시간대: {exercise_time}")

    if predicted_calories >= 300 or duration_hours >= 1:
        print(
            "운동 전 탄수화물: 가벼운 섭취를 권장합니다 "
            "(운동 30–60분 전 탄수화물 15–30 g)."
        )
    else:
        print(
            "운동 전 탄수화물: 별도 권장 기준에 해당하지 않습니다 "
            "(예상 소모량 300 kcal 미만, 운동 60분 미만)."
        )

    protein_target_g = weight_kg * 0.3
    water_min_liters = duration_hours * 0.4
    water_max_liters = duration_hours * 0.8
    print(f"운동 후 단백질 목표량: 약 {protein_target_g:.0f} g")
    print(
        "운동 후 수분 보충 참고량: "
        f"{water_min_liters:.1f}–{water_max_liters:.1f} L "
        "(운동 시간당 0.4–0.8 L 기준)"
    )
    print("수분량은 추정치이므로 갈증과 땀 배출량에 맞춰 보충하세요.")


def print_calorie_goal_progress(
    predicted_calories: float,
    goal_calories: float,
    duration_hours: float,
) -> None:
    achievement_rate = predicted_calories / goal_calories * 100
    print("\n목표 칼로리 달성률 및 추가 운동 시간")
    print(f"목표 칼로리 대비 달성률: {achievement_rate:.1f}%")

    if predicted_calories >= goal_calories:
        excess_calories = predicted_calories - goal_calories
        print(f"목표를 달성했습니다. 초과 달성 칼로리: {excess_calories:.1f} kcal")
        return

    remaining_calories = goal_calories - predicted_calories
    calories_per_minute = predicted_calories / (duration_hours * 60)
    additional_minutes = remaining_calories / calories_per_minute
    print(f"목표까지 남은 칼로리: {remaining_calories:.1f} kcal")
    print(f"현재 운동 강도: 분당 {calories_per_minute:.2f} kcal")
    print(f"추가로 필요한 운동 시간: 약 {additional_minutes:.1f}분")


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
    goal_calories = prompt_float("목표 소모 칼로리 (kcal)", positive=True)
    print_calorie_goal_progress(
        predicted_calories=prediction,
        goal_calories=goal_calories,
        duration_hours=exercise_info["Session_Duration (hours)"],
    )

    exercise_time = prompt_exercise_time()
    print_nutrition_guide(
        predicted_calories=prediction,
        weight_kg=weight,
        duration_hours=exercise_info["Session_Duration (hours)"],
        exercise_time=exercise_time,
    )


if __name__ == "__main__":
    main()

    