

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class FramePrediction:
    frame_number: int
    timestamp: float
    state_label: int
    state_name: str
    rep_count: int
    rep_transition: bool
    center_of_mass_y: float


class PredictionLogger:
    """Collects and writes frame-by-frame pose analysis predictions."""

    def __init__(self, output_path: str, label_descriptions: Dict[int, str]):
     
        self.output_path = Path(output_path)
        self.label_descriptions = label_descriptions
        self.predictions: List[FramePrediction] = []
        self.last_rep_count = 0

    def log_frame(
        self,
        frame_num: int,
        timestamp: float,
        state_label: int,
        rep_count: int,
        com_y: float
    ) -> None:
        """
        Record prediction for a single frame.

        Args:
            frame_num: Frame number in the video
            timestamp: Timestamp of the frame in seconds
            state_label: Numeric state label (e.g., 0-5)
            rep_count: Current rep count at this frame
            com_y: Center of mass Y coordinate
        """
        # Detect rep transition
        rep_transition = rep_count > self.last_rep_count
        self.last_rep_count = rep_count

        # Get human-readable state name
        state_name = self.label_descriptions.get(state_label, f"Unknown({state_label})")

        # Create and store prediction
        prediction = FramePrediction(
            frame_number=frame_num,
            timestamp=timestamp,
            state_label=state_label,
            state_name=state_name,
            rep_count=rep_count,
            rep_transition=rep_transition,
            center_of_mass_y=com_y
        )
        self.predictions.append(prediction)

    def get_rep_transitions(self) -> List[Tuple[int, int, float, str]]:
        """
        Get list of all rep transitions.

        Returns:
            List of tuples: (frame_number, rep_number, timestamp, state_name)
        """
        transitions = []
        for pred in self.predictions:
            if pred.rep_transition:
                transitions.append((
                    pred.frame_number,
                    pred.rep_count,
                    pred.timestamp,
                    pred.state_name
                ))
        return transitions

    def _calculate_state_distribution(self) -> Dict[str, Tuple[int, float]]:
        """
        Calculate distribution of states across all frames.

        Returns:
            Dictionary mapping state names to (count, percentage)
        """
        state_counts: Dict[str, int] = {}
        total_frames = len(self.predictions)

        for pred in self.predictions:
            state_counts[pred.state_name] = state_counts.get(pred.state_name, 0) + 1

        # Calculate percentages
        distribution = {
            state: (count, (count / total_frames * 100) if total_frames > 0 else 0.0)
            for state, count in state_counts.items()
        }

        return distribution

    def write_to_file(self) -> None:
        """Write all predictions to output file in CSV format with summary."""
        if not self.predictions:
            print(f"Warning: No predictions to write to {self.output_path}")
            return

        try:
            # Ensure output directory exists
            self.output_path.parent.mkdir(parents=True, exist_ok=True)

            with open(self.output_path, 'w', newline='') as f:
                # Write CSV header and data
                writer = csv.writer(f)
                writer.writerow([
                    'Frame',
                    'Timestamp',
                    'State_Label',
                    'State_Name',
                    'Rep_Count',
                    'Rep_Transition',
                    'COM_Y'
                ])

                for pred in self.predictions:
                    writer.writerow([
                        pred.frame_number,
                        f"{pred.timestamp:.3f}",
                        pred.state_label,
                        pred.state_name,
                        pred.rep_count,
                        pred.rep_transition,
                        f"{pred.center_of_mass_y:.2f}"
                    ])

                # Write summary section
                f.write("\n")
                f.write("=== SUMMARY ===\n")
                f.write(f"Total Frames: {len(self.predictions)}\n")
                f.write(f"Total Reps: {self.last_rep_count}\n")
                f.write("\n")

                # Write rep transitions
                transitions = self.get_rep_transitions()
                if transitions:
                    f.write("Rep Transitions:\n")
                    for frame_num, rep_num, timestamp, state_name in transitions:
                        f.write(f"  Rep {rep_num}: Frame {frame_num} ({timestamp:.3f}s) - {state_name}\n")
                    f.write("\n")

                # Write state distribution
                distribution = self._calculate_state_distribution()
                if distribution:
                    f.write("State Distribution:\n")
                    for state_name, (count, percentage) in sorted(distribution.items()):
                        f.write(f"  {state_name}: {count} frames ({percentage:.1f}%)\n")

            print(f"Prediction log saved to: {self.output_path}")

        except Exception as e:
            print(f"Error writing prediction log to {self.output_path}: {e}")
