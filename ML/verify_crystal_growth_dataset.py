from pathlib import Path
import numpy as np

dataset_path = Path(__file__).resolve().parent / "crystal_growth_dataset.npz"

with np.load(dataset_path) as data:
    print("Chei găsite:", list(data.keys()))
    X_train, Y_train = data["X_train"], data["Y_train"]
    X_val, Y_val = data["X_val"], data["Y_val"]
    X_test, Y_test = data["X_test"], data["Y_test"]

# 1. Verificare forme și tipuri
assert X_train.shape == (8000, 1, 32, 32), f"Formă neașteptată: {X_train.shape}"
assert X_val.shape == (1000, 1, 32, 32)
assert X_test.shape == (1000, 1, 32, 32)

# 2. Verificare valori strict binare {0, 1}
for name, arr in [("X_train", X_train), ("Y_train", Y_train), ("X_test", X_test), ("Y_test", Y_test)]:
    unique_vals = np.unique(arr)
    assert set(unique_vals).issubset({0, 1}), f"{name} conține alte valori decât 0 și 1: {unique_vals}"

# 3. Verificare nuclee inițiale (între 1 și 5 celule active per exemplu)
seeds_per_sample = X_train.sum(axis=(1, 2, 3))
print(f"Nuclee inițiale per exemplu -> min: {seeds_per_sample.min()}, max: {seeds_per_sample.max()}, medie: {seeds_per_sample.mean():.2f}")
assert seeds_per_sample.min() >= 1 and seeds_per_sample.max() <= 5

# 4. Verificare creștere monotonă (tot ce era 1 în X rămâne 1 în Y, și cristalul a crescut)
assert np.all(Y_train >= X_train), "EROARE: Celule de cristal au dispărut între X și Y!"
final_cells = Y_train.sum(axis=(1, 2, 3))
print(f"Celule cristal după 8 pași  -> min: {final_cells.min()}, max: {final_cells.max()}, medie: {final_cells.mean():.2f}")
assert np.all(final_cells > seeds_per_sample), "EROARE: Unele cristale nu au crescut deloc!"

# 5. Verificare duplicate în X_train
unique_inputs = np.unique(X_train.reshape(len(X_train), -1), axis=0)
print(f"Exemple unice în X_train: {len(unique_inputs)} / {len(X_train)}")

# 6. Afișare ASCII a primului exemplu (t=0 vs t=8)
def render_ascii(grid_2d: np.ndarray) -> str:
    return "\n".join("".join("#" if cell == 1 else "." for cell in row) for row in grid_2d)

print("\n--- EXEMPLU 0: STARE INIȚIALĂ (X_train[0]) ---")
print(render_ascii(X_train[0, 0]))
print("\n--- EXEMPLU 0: STARE FINALĂ DUPĂ 8 PAȘI (Y_train[0]) ---")
print(render_ascii(Y_train[0, 0]))
train_hashes = {x.tobytes() for x in X_train}
val_hashes = {x.tobytes() for x in X_val}
test_hashes = {x.tobytes() for x in X_test}

assert len(train_hashes) == len(X_train), "Duplicate în X_train!"
assert len(val_hashes) == len(X_val), "Duplicate în X_val!"
assert len(test_hashes) == len(X_test), "Duplicate în X_test!"
assert len(train_hashes & val_hashes) == 0, "Suprapunere între train și val!"
assert len(train_hashes & test_hashes) == 0, "Suprapunere între train și test!"
assert len(val_hashes & test_hashes) == 0, "Suprapunere între val și test!"
print("✅ 0 duplicate interne și 0 suprapuneri între train / val / test!")
print("\n✅ TOATE VERIFICĂRILE AU TRECUT CU SUCCES!")