import pandas as pd


class ResultLogger:

    def __init__(self):

        self.results = []

    def add_result(self, result_dict):

        self.results.append(result_dict)

    def save_results(self):

        df = pd.DataFrame(self.results)

        df.to_excel("results/experiment_results.xlsx", index=False)
