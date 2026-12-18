import argparse


def main():
    import matplotlib.pyplot as plt
    import pandas as pd

    parser = argparse.ArgumentParser(description="Гистограмма курсового угла.")
    parser.add_argument("--data", default="data/robot_data_with_chunks.csv")
    args = parser.parse_args()
    df = pd.read_csv(args.data)

    plt.hist(df["ang"], bins=100, align="mid")
    plt.xlabel("Угол, рад")
    plt.ylabel("Частота")
    plt.title("Курсовой угол")
    plt.show()


if __name__ == "__main__":
    main()

