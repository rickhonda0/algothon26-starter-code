import pandas as pd

PATH = "prices.txt"

class Data:

    def __init__(self, path=PATH):
        self.raw = pd.read_csv(path, sep=r"\s+")
        self.prices = None
        self.returns = None

    def get_prices(self):
        if self.prices is None:
            self.prices = self.raw
        return self.prices

    def get_returns(self):
        if self.returns is None:
            df = self.get_prices()
            self.returns = df.pct_change().dropna()
        return self.returns
    


    
