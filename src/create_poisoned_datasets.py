import pandas as pd
import numpy as np
import os

# Input file
input_path = "data/v0/transactions_2022.csv"

# Output folder
output_dir = "data/poisoned"
os.makedirs(output_dir, exist_ok=True)

# Poisoning rates
poison_rates = {
    "poisoned_2_percent.csv": 0.02,
    "poisoned_8_percent.csv": 0.08,
    "poisoned_20_percent.csv": 0.20,
}

print("Loading clean dataset...")
df = pd.read_csv(input_path)

# Identify all class=0 (non-fraud) indices
class0_indices = df[df["Class"] == 0].index

print(f"Total samples: {len(df)}")
print(f"Non-fraudulent samples (Class=0): {len(class0_indices)}")

# Generate poisoned datasets
for filename, rate in poison_rates.items():
    num_to_flip = int(len(class0_indices) * rate)

    print(f"\nCreating {filename} — flipping {num_to_flip} labels ({rate*100}%)")

    # Copy dataset
    poisoned_df = df.copy()

    # Randomly sample indices to flip
    flip_indices = np.random.choice(class0_indices, size=num_to_flip, replace=False)

    # Flip class from 0 → 1
    poisoned_df.loc[flip_indices, "Class"] = 1

    # Save file
    output_path = os.path.join(output_dir, filename)
    poisoned_df.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")

print("\nPoisoned dataset generation completed.")
