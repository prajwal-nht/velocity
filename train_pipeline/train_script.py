import os
from pathlib import Path
from time import strftime
from typing import Optional

import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from functools import partial

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import logging
import sys

# local imports
from train_pipeline.ExerciseData import create_loaders
from models.bigru import ImprovedBiGRUModel
from utils.logging_utils import get_logger
from utils.profiler import Profiler


def train_and_validate(
        model,
        train_loader,
        val_loader,
        test_loader,
        train_dataset,
        epochs,
        lr,
        device,
        output_dir,
        dummy_input,
        logger=None,
        debug=False,
        summary_writer: Optional[SummaryWriter]=None,
):
    """
    Train and validate model, saving the best model, then evaluate on test set.

    :param model: a PyTorch model
    :param train_loader: DataLoader for training
    :param val_loader: DataLoader for validation
    :param test_loader: DataLoader for testing
    :param train_dataset: the training ExerciseData object (for re-calling .preprocess_epoch())
    :param epochs: total number of epochs
    :param lr: learning rate
    :param device: "cuda" or "cpu"
    :param output_dir: path to save model, plots, etc.
    :param logger: shared logger instance
    :param debug: bool flag
    """
    logger = logger or get_logger('Training', log_dir="logs", level=logging.DEBUG if debug else logging.INFO)
    logger.info("[train_and_validate] Starting training procedure.")

    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_accuracy = 0.0
    best_model_path = os.path.join(output_dir, "best_model.pth")

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    # Start main training loop
    for epoch in range(epochs):
        logger.info(f"===> Running epoch {epoch + 1}/{epochs}")
        with Profiler(f"Epoch_Train"):
            model.train()
            train_loss, correct, total = 0.0, 0, 0

            # We might want to shuffle or re-preprocess windows each epoch
            train_dataset.preprocess_epoch()

            # train loop
            for X_video, Y_video in tqdm(train_loader, total=len(train_loader), desc=f"Train Epoch {epoch + 1}"):
                # X_video shape => (batch, max_windows, window_size, input_dim)
                # Y_video shape => (batch, max_windows, window_size)
                batch_size, max_windows = X_video.shape[0], X_video.shape[1]

                # We'll iterate over each "window" dimension in X_video
                for i in range(max_windows):
                    X_batch = X_video[:, i].to(device)  # shape => (batch, window_size, input_dim)
                    Y_batch = Y_video[:, i].to(device)  # shape => (batch, window_size)

                    optimizer.zero_grad()
                    outputs = model(X_batch)  # shape => (batch, window_size, num_classes)
                    outputs = outputs.view(-1, outputs.size(-1))  # => (batch*window_size, num_classes)
                    Y_batch = Y_batch.view(-1)  # => (batch*window_size,)

                    # Mask out padded frames
                    mask = (Y_batch != -1)
                    if mask.sum().item() == 0:
                        continue  # Skip batches where all targets are padded

                    masked_outputs = outputs[mask]
                    masked_targets = Y_batch[mask]

                    loss = criterion(masked_outputs, masked_targets)
                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()

                    _, predicted = masked_outputs.max(1)
                    correct += (predicted == masked_targets).sum().item()
                    total += mask.sum().item()

            optimizer.zero_grad()
            # Add memory logging
            # logger.debug(f"GPU Memory - Allocated: {torch.cuda.memory_allocated() / 1e6:.2f}MB, "
            #              f"Cached: {torch.cuda.memory_reserved() / 1e6:.2f}MB")

            # End train loop
            train_accuracy = 100.0 * correct / total if total > 0 else 0.0
            # train_losses.append(train_loss / len(train_loader))
            train_loss = train_loss / len(train_loader)
            summary_writer.add_scalar("loss/train", train_loss, epoch)
            summary_writer.add_scalar("accuracy/train", train_accuracy, epoch)
            # train_accuracies.append(train_accuracy)

        # Validation
        with Profiler(f"Epoch_Val"):
            model.eval()
            val_loss, correct, total = 0.0, 0, 0
            with torch.no_grad():
                for X_video, Y_video in tqdm(val_loader, total=len(val_loader), desc=f"Val Epoch {epoch + 1}"):
                    batch_size, max_windows = X_video.shape[0], X_video.shape[1]
                    for i in range(max_windows):
                        X_batch = X_video[:, i].to(device)
                        Y_batch = Y_video[:, i].to(device)

                        outputs = model(X_batch)
                        outputs = outputs.view(-1, outputs.size(-1))
                        Y_batch = Y_batch.view(-1)

                        # no mask =>  we do mask if ignoring -1
                        mask = (Y_batch != -1)
                        if mask.sum().item() == 0:
                            logger.debug("Empty mask in validation batch")
                            continue

                        masked_outputs = outputs[mask]
                        masked_targets = Y_batch[mask]

                        loss = criterion(masked_outputs, masked_targets)
                        val_loss += loss.item()

                        _, predicted = masked_outputs.max(1)
                        correct += (predicted == masked_targets).sum().item()
                        total += mask.sum().item()

            val_accuracy = 100.0 * correct / total if total > 0 else 0.0
            # val_losses.append(val_loss / len(val_loader))
            val_loss = val_loss / len(val_loader)
            summary_writer.add_scalar("loss/val", val_loss, epoch)
            summary_writer.add_scalar("accuracy/val", val_accuracy, epoch)
            # val_accuracies.append(val_accuracy)

        logger.info(
            f"[Epoch {epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%"
        )

        # Save best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_model_path = os.path.join(output_dir, f"best_model_e{epoch}.pth")
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"New best model saved to {best_model_path}")
            onnx_path = os.path.join(output_dir, f"best_model_e{epoch}.onnx")
            torch.onnx.export(model, dummy_input, onnx_path, opset_version=11)
            logger.info(f"Saved best onnx model to {onnx_path}")

        # Plot metrics
        # plot_metrics(train_losses, val_losses, train_accuracies, val_accuracies, output_dir)

    # Evaluate on test set
    with Profiler("EvaluateTestSet"):
        evaluate_model(model, test_loader, device, best_model_path, output_dir, logger=logger)


def evaluate_model(model, test_loader, device, best_model_path, output_dir, logger=None):
    logger = logger or get_logger('Training', log_dir="logs", level=logging.INFO)
    logger.info("[evaluate_model] Loading best model and evaluating on test set.")

    try:
        logger.info(f"Loading best model from {best_model_path}")
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.to(device)
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise

    model.eval()
    all_targets, all_predictions = [], []

    with torch.no_grad(), Profiler("TestInference"):
        for X_video, Y_video in tqdm(test_loader, total=len(test_loader), desc="Test Set"):
            batch_size, max_windows = X_video.shape[0], X_video.shape[1]
            for i in range(max_windows):
                X_batch = X_video[:, i].to(device)
                Y_batch = Y_video[:, i].to(device)

                # with torch.cuda.amp.autocast():  # Added autocast
                outputs = model(X_batch)
                outputs = outputs.view(-1, outputs.size(-1))
                Y_batch = Y_batch.view(-1)

                mask = (Y_batch != -1)
                if mask.sum().item() == 0:
                    continue

                masked_outputs = outputs[mask]
                masked_targets = Y_batch[mask]

                _, predicted = masked_outputs.max(1)
                all_targets.extend(masked_targets.tolist())
                all_predictions.extend(predicted.tolist())

    # Detailed metrics logging
    logger.info("Calculating final metrics...")
    precision, recall, f1, accuracy = evaluate_metrics(all_targets, all_predictions)

    logger.info("\n=== Final Test Results ===")
    logger.info(f"| {'Metric':<10} | {'Value':<7} |")
    logger.info(f"| {'-' * 10} | {'-' * 7} |")
    logger.info(f"| Precision  | {precision:.4f} |")
    logger.info(f"| Recall     | {recall:.4f} |")
    logger.info(f"| F1 Score   | {f1:.4f} |")
    logger.info(f"| Accuracy   | {accuracy:.2f}% |")
    logger.info("==========================")

    create_and_plot_confusion_matrix(all_targets, all_predictions, output_dir)
    return precision, recall, f1, accuracy


def evaluate_metrics(y_true, y_pred):
    from sklearn.metrics import precision_score, recall_score, f1_score
    precision = precision_score(y_true, y_pred, average="macro")
    recall = recall_score(y_true, y_pred, average="macro")
    f1 = f1_score(y_true, y_pred, average="macro")
    accuracy = 100.0 * sum(np.array(y_true) == np.array(y_pred)) / len(y_true)
    return precision, recall, f1, accuracy


def plot_metrics(train_losses, val_losses, train_accuracies, val_accuracies, output_dir):
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.legend()
    plt.title("Loss per Epoch")
    plt.savefig(os.path.join(output_dir, "loss_plot.png"))
    plt.close()

    plt.figure()
    plt.plot(train_accuracies, label="Train Accuracy")
    plt.plot(val_accuracies, label="Validation Accuracy")
    plt.legend()
    plt.title("Accuracy per Epoch")
    plt.savefig(os.path.join(output_dir, "accuracy_plot.png"))
    plt.close()


def create_and_plot_confusion_matrix(all_targets, all_predictions, output_dir):
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    cm = confusion_matrix(all_targets, all_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.ylabel("True Labels")
    plt.xlabel("Predicted Labels")
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()


def main(config_path="train_pipeline/train_config.yaml", debug=True):
    """
    Main entry point for training.
    We'll add Profiler around main steps, a shared logger, etc.
    """

    logger = get_logger('Training', log_dir="logs", level=logging.DEBUG if debug else logging.INFO)

    with Profiler("MainTrain"):
        logger.info("[main] Loading train config from %s", config_path)
        with open(config_path, "r") as f:
            train_config = yaml.safe_load(f)
        experiment_name = f"{strftime('%Y-%m-%d_%H-%M-%S')}_{train_config['experiment_name']}"
        output_dir = Path(train_config["output_path"]) / experiment_name
        output_dir.mkdir(parents=True, exist_ok=True)
        tensorboard_log_dir = Path(train_config["tensorboard_path"]) / experiment_name
        tensorboard_log_dir.mkdir(parents=True, exist_ok=True)
        summary_writer = SummaryWriter(log_dir=tensorboard_log_dir.as_posix())



        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device={device}")
        # Add explicit CUDA initialization

        # System info logging
        logger.info("=== System Configuration ===")
        logger.info(f"PyTorch version: {torch.__version__}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"CUDA version: {torch.version.cuda}")
            logger.info(f"cuDNN version: {torch.backends.cudnn.version()}")
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"Python version: {sys.version}")
        logger.info("============================")

        if torch.cuda.is_available():
            torch.cuda.init()
            torch.cuda.empty_cache()
            torch.cuda.set_device(0)
            logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")

        # os.makedirs(train_config['output_dir'], exist_ok=True)

        model = ImprovedBiGRUModel(
            input_size=train_config['input_size'],
            hidden_size=train_config['hidden_size'],
            num_classes=train_config['num_classes']
        ).to(device)

        # state_dict = torch.load(os.path.join('output/best_model.pth'), map_location=torch.device(device))
        # model.load_state_dict(state_dict)

        # Build dataloaders
        logger.info("[main] Creating dataloaders...")
        train_loader, val_loader, test_loader, train_dataset = create_loaders(
            data_path=train_config['data_path'],
            window_size=train_config['window_size'],
            stride=train_config['stride'],
            batch_size=train_config['batch_size'],
            test_size=train_config['test_size'],
            val_size=train_config['val_size'],
            config_path=config_path,
            label_strategy=train_config.get('label_strategy', 'first'),
            debug=debug,
            n_videos=train_config.get('n_videos'),
        )

        # set dummy input for onnx converting
        dummy_input = torch.randn(1, train_config['window_size'], train_config['input_size']).to(device)

        # Start training/validation
        train_and_validate(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            train_dataset=train_dataset,
            epochs=train_config['num_epochs'],
            lr=train_config['lr'],
            device=device,
            output_dir=output_dir.as_posix(),
            dummy_input=dummy_input,
            logger=logger,
            debug=debug,
            summary_writer=summary_writer,
        )

        summary_writer.close()
        # ONNX Conversion
        onnx_path = os.path.join(output_dir.as_posix(), "best_model.onnx")
        torch.onnx.export(model, dummy_input, onnx_path, opset_version=11)
        logger.info(f"[main] ONNX model saved to {onnx_path}")

    # Print the final profiler stats
    Profiler.print()


if __name__ == "__main__":
    main()
