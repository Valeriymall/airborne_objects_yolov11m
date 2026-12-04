from ultralytics.models.yolo.detect import DetectionTrainer


class SeparateValLoaderTrainer(DetectionTrainer):

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):

        if mode == "train":
            return super().get_dataloader(
                dataset_path,
                batch_size=batch_size,
                rank=rank,
                mode=mode,
            )

        # Validation: smaller batch, no worker subprocesses
        original_workers = self.args.workers

        try:
            self.args.workers = 0

            return super().get_dataloader(
                dataset_path,
                batch_size=8,
                rank=rank,
                mode="val",
            )

        finally:
            self.args.workers = original_workers
