from datasets import load_dataset


def main():
    ds = load_dataset("sagnikrayc/clasheval", split="train")
    print(ds)
    print("Columns:")
    for col in ds.column_names:
        print(" -", col)
    print("\nFirst example:")
    print(ds[0])


if __name__ == "__main__":
    main()
