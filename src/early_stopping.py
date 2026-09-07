import copy


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = float("inf")
        self.counter = 0
        self.best_params = None

    # Returns if training shoud be stopped
    def __call__(self, val_loss, network, verbose=True):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_params = copy.deepcopy(network.state_dict())

        else:
            self.counter += 1
            if verbose:
                print(
                    f"{'/' * self.counter}"
                    f" Early stopping counter: [{self.counter}/{self.patience}]"
                    f" (Loss to beat: {self.best_loss - self.min_delta:.4f})"
                )

            if self.counter >= self.patience:
                return True
                
        return False