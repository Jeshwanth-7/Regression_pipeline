from datetime import datetime


class ExperimentManager:

    def __init__(self):

        self.counter = 0

    def next_experiment(self):

        self.counter += 1

        return f"EXP_{self.counter:06d}"

    def timestamp(self):

        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
