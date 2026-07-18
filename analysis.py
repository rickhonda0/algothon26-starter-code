from data_extract import Data
from distribution_viz import save_distribution_report
from output_logger import create_output_dir

def main():
    returns = Data().get_returns()
    output_dir = create_output_dir("distribution_visuals")
    moments = save_distribution_report(returns, output_dir, population=False)

    print(f"Saved distribution report to {output_dir}")
    print(moments.to_string(float_format=lambda x: f"{x: .6f}"))


if __name__ == "__main__":
    main()
