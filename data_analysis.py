import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import normaltest

DATA_PATH = "jazz_classical_fusion_dataset.csv"

df = pd.read_csv(DATA_PATH)

print("ПУНКТ 3")
print("\nПервые 5 строк:")
print(df.head())

print("\nПоследние 5 строк:")
print(df.tail())

print("\nИнформация о типах данных:")
df.info()

print("\nОсновная статистическая информация:")
print(df.describe(include="all"))
print(f"Размер до удаления дубликатов: {df.shape}")
print(f"\nУдалено дубликатов строк: {df.duplicated().sum()}")
df = df.drop_duplicates()
print(f"Размер после удаления дубликатов: {df.shape}")


print("ПУНКТ 4")

df = df.rename(columns={"listener_score": "listener_rating"})
print("Столбцы после переименования:")
print(df.columns.tolist())


print("ПУНКТ 5")

plt.figure()
sns.histplot(df["tempo"].dropna(), kde=True)
plt.title("Гистограмма распределения tempo")
plt.xlabel("tempo")
plt.ylabel("Частота")
plt.savefig("hist_tempo.png", dpi=300, bbox_inches="tight")
plt.close()
print("Сохранено: hist_tempo.png")

plt.figure()
sns.boxplot(x=df["tempo"].dropna())
plt.title("Ящик с усами для tempo")
plt.xlabel("tempo")
plt.savefig("box_tempo.png", dpi=300, bbox_inches="tight")
plt.close()
print("Сохранено: box_tempo.png")

style_counts = df["style"].value_counts()
plt.figure()
plt.pie(
    style_counts.values,
    labels=style_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Распределение записей по style")
plt.savefig("pie_style.png", dpi=300, bbox_inches="tight")
plt.close()
print("Сохранено: pie_style.png")

numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    square=True,
    cbar_kws={"shrink": 0.8}
)
plt.title("Тепловая карта корреляций числовых признаков")
plt.savefig("corr_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()
print("Сохранено: corr_heatmap.png")

plt.figure()
sns.countplot(data=df, x="style", hue="articulation")
plt.title("Количество записей по style и articulation")
plt.xlabel("style")
plt.ylabel("Количество")
plt.legend(title="articulation")
plt.savefig("countplot_style_articulation.png", dpi=300, bbox_inches="tight")
plt.close()
print("Сохранено: countplot_style_articulation.png")


print("ПУНКТ 6")
print("Пропуски до заполнения:")
print(df.isna().sum())

int_cols = ["tempo", "listener_rating"]
float_cols = [
    "rhythm_complexity",
    "melodic_improvisation",
    "harmonic_complexity",
    "dynamics"
]

for col in df.columns:
    if df[col].isna().any():
        if col in int_cols:
            fill_value = df[col].median()
            print(f"{col}: заполнение медианой = {fill_value}")
        elif col in float_cols:
            fill_value = df[col].mean()
            print(f"{col}: заполнение средним = {fill_value}")
        else:
            fill_value = df[col].mode()[0]
            print(f"{col}: заполнение модой = {fill_value}")
        df[col] = df[col].fillna(fill_value)

print("\nПропуски после заполнения:")
print(df.isna().sum())


print("ПУНКТ 7")
feature = "tempo"
sample_size = 200
sample = df[feature].dropna().sample(n=sample_size, random_state=0)

stat, p_value = normaltest(sample)
print(f"Признак: {feature}")
print(f"Размер выборки: {len(sample)}")
print(f"Статистика normaltest: {stat:.6f}")
print(f"p-value: {p_value:.6f}")

alpha = 0.05
if p_value < alpha:
    print("p < 0.05, нулевая гипотеза о нормальности отвергается.")
else:
    print("p >= 0.05, нет оснований отвергать гипотезу о нормальности.")


print("ПУНКТ 8")
categorical_cols = ["style", "articulation"]

df = pd.get_dummies(
    df,
    columns=categorical_cols,
    drop_first=False,
    dtype=int
)
print("Выполнено one-hot кодирование всех категориальных признаков.")



print("ПУНКТ 9")
output_csv = "preprocessed_dataset.csv"
df.to_csv(output_csv, index=False)
print(f"Предобработанный датасет сохранён: {output_csv}")