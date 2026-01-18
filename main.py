import argparse
import os

import torch
import pandas as pd
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from model_cross import ModelCross
from dataset_ucsf import BrainDataset, clean_data
from config import get_mgmt_config, modify_config


def parse_args():
    parser = argparse.ArgumentParser(description="Train CrossModalViT for brain tumor classification")

    # Data arguments
    parser.add_argument("--data_dir", type=str, default="ucsf-data", help="Path to data directory")
    parser.add_argument("--labels_csv", type=str, default="labels.csv", help="Path to labels CSV file")
    parser.add_argument("--modalities", type=str, nargs="+", default=["T1c", "T2"], help="MRI modalities to use")

    # Training arguments
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of dataloader workers")

    # Model arguments
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden dimension")
    parser.add_argument("--mlp_dim", type=int, default=2048, help="MLP dimension")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--num_multi_blocks", type=int, default=2, help="Number of multi-scale blocks")
    parser.add_argument("--num_self_blocks", type=int, default=2, help="Number of self-attention blocks per modality")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing")

    # Scheduler arguments
    parser.add_argument("--t_max", type=int, default=50, help="T_max for cosine annealing scheduler")
    parser.add_argument("--eta_min", type=float, default=1e-6, help="Minimum learning rate")

    # Other arguments
    parser.add_argument("--img_aug", action="store_true", help="Enable image augmentation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--accelerator", type=str, default="auto", help="Accelerator (auto, gpu, cpu, mps)")
    parser.add_argument("--devices", type=int, default=1, help="Number of devices")
    parser.add_argument("--precision", type=str, default="32", help="Training precision (32, 16-mixed, bf16-mixed)")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory for checkpoints")
    parser.add_argument("--resume_from", type=str, default=None, help="Path to checkpoint to resume from")

    return parser.parse_args()


def setup_config(args):
    """Setup model configuration from arguments."""
    config = get_mgmt_config()

    params = {
        "hidden_dim": args.hidden_dim,
        "mlp_dim": args.mlp_dim,
        "num_heads": args.num_heads,
        "num_multi_blocks": args.num_multi_blocks,
        "num_self_blocks": args.num_self_blocks,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "num_modalities": len(args.modalities),
        "img_aug": args.img_aug,
        "optim_params": {
            "T_max": args.t_max,
            "eta_min": args.eta_min,
        },
        # Cross attention order: modality 0 attends to modality 1's tokens
        "attn_order": {str(i): str((i + 1) % len(args.modalities)) for i in range(len(args.modalities))},
    }

    config = modify_config(config, params)
    return config


def load_data(args, config):
    """Load and split data into train/val/test sets."""
    data = pd.read_csv(args.labels_csv)
    data = clean_data(data, target=config.target)

    # Split: 70% train, 15% val, 15% test
    train_data, temp_data = train_test_split(
        data, test_size=0.3, random_state=args.seed, stratify=data[config.target]
    )
    val_data, test_data = train_test_split(
        temp_data, test_size=0.5, random_state=args.seed, stratify=temp_data[config.target]
    )

    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")
    print(f"Test samples: {len(test_data)}")

    return train_data, val_data, test_data


def create_dataloaders(train_data, val_data, test_data, config, args):
    """Create train, validation, and test dataloaders."""
    train_dataset = BrainDataset(
        data=train_data,
        config=config,
        types=tuple(args.modalities),
        is_train=True,
        folder=args.data_dir
    )

    val_dataset = BrainDataset(
        data=val_data,
        config=config,
        types=tuple(args.modalities),
        is_train=False,
        folder=args.data_dir
    )

    test_dataset = BrainDataset(
        data=test_data,
        config=config,
        types=tuple(args.modalities),
        is_train=False,
        folder=args.data_dir
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0
    )

    return train_loader, val_loader, test_loader


def setup_callbacks(args):
    """Setup training callbacks."""
    callbacks = [
        ModelCheckpoint(
            dirpath=args.checkpoint_dir,
            filename="crossmodal-vit-{epoch:02d}-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=15,
            mode="min",
            verbose=True
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    return callbacks


def main():
    args = parse_args()

    # Set seed for reproducibility
    L.seed_everything(args.seed)

    # Setup configuration
    config = setup_config(args)
    print("Configuration:")
    print(config)

    # Load and split data
    train_data, val_data, test_data = load_data(args, config)

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_data, val_data, test_data, config, args
    )

    # Initialize model
    model = ModelCross(config)

    # Setup callbacks and logger
    callbacks = setup_callbacks(args)
    logger = TensorBoardLogger("logs", name="crossmodal_vit")

    # Initialize trainer
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=1,
        enable_progress_bar=True,
        deterministic=True,
    )

    # Train model
    print("\nStarting training...")
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=args.resume_from
    )

    # Test model
    print("\nRunning test evaluation...")
    trainer.test(model, dataloaders=test_loader, ckpt_path="best")

    print("\nTraining complete!")
    print(f"Best model saved at: {trainer.checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    main()
