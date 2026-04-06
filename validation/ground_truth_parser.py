
import csv
from typing import Dict, List, Tuple


class GroundTruthParser:
    
    def __init__(self, csv_path: str, cycle: str = "up_first", sequence: list = None):
        self.csv_path = csv_path
        self.frames = []
        self.states = []
        self.cycle = cycle  # "up_first" (push_press) or "down_first" (squat, deadlift) or "up_down" (deadlift1) or "custom"
        self.sequence = sequence  # Custom sequence like ['going_up', 'flip', 'catch'] for powerclean
        
    def load(self) -> None:
        """Load CSV file and parse frame states."""
        with open(self.csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.frames.append(int(row['Frame']))
                self.states.append(row['Tag'])
    
    def count_reps(self) -> int:
        rep_count = 0
        
        # Custom sequence mode (drives directly from config pose_sequence)
        if self.cycle == "custom" and self.sequence:
            sequence_idx = 0
            for state in self.states:
                # Clean the state tag to match our normalized sequence names
                state_clean = state.strip().lower()
                
                if state_clean == self.sequence[sequence_idx]:
                    sequence_idx += 1
                    if sequence_idx == len(self.sequence):
                        # Completed full sequence
                        rep_count += 1
                        sequence_idx = 0
                # Don't reset if we hit minor rest states not in sequence
                # Only reset if we hit a state that belongs to a DIFFERENT part of the sequence we aren't at
                elif any(state_clean == s for i, s in enumerate(self.sequence) if i != sequence_idx):
                     # Reset if we hit a sequence state out of order
                     # E.g., if we were at 'going_down' (idx 1) but hit 'going_up' (idx 0) again
                     if state_clean == self.sequence[0]:
                         sequence_idx = 1 # Start over with second state
                     else:
                         sequence_idx = 0
            return rep_count
        
        # Standard up/down cycles
        in_rep = False
        seen_down = False
        seen_up = False

        for state in self.states:
            if self.cycle == "up_down":
                # Deadlift1: going_up -> (maybe rest_up) -> going_down
                if state == 'going_up':
                    if seen_up and seen_down:
                        rep_count += 1
                        seen_down = False
                    seen_up = True
                elif state == 'going_down' and seen_up:
                    seen_down = True
                elif state in ['rest_down', 'unlabelled', 'positioning']:
                    if seen_up and seen_down:
                        rep_count += 1
                    seen_up = False
                    seen_down = False
                # rest_up is intentionally ignored to allow transition from up to down
            elif self.cycle == "down_first":
                # Deadlift/Squat: down -> up -> rest = 1 rep
                if state == 'going_down':
                    in_rep = True
                    seen_down = True
                    seen_up = False
                elif state == 'going_up' and seen_down:
                    seen_up = True
                elif state in ['rest_up', 'rest_down', 'unlabelled'] and seen_down and seen_up:
                    # Completed full rep
                    rep_count += 1
                    in_rep = False
                    seen_down = False
                    seen_up = False
            else:
                # Push press: up -> down -> rest = 1 rep
                if state == 'going_up':
                    in_rep = True
                    seen_up = True
                    seen_down = False
                elif state == 'going_down' and seen_up:
                    seen_down = True
                elif state in ['rest_up', 'rest_down', 'unlabelled'] and seen_up and seen_down:
                    # Completed full rep
                    rep_count += 1
                    in_rep = False
                    seen_up = False
                    seen_down = False

        return rep_count
    
    def get_state_distribution(self) -> Dict[str, int]:
        """Get count of each state in the video."""
        distribution = {}
        for state in self.states:
            distribution[state] = distribution.get(state, 0) + 1
        return distribution
    
    def get_rep_frames(self) -> List[Tuple[int, int]]:
       
        reps = []
        rep_start = None
        in_rep = False
        seen_going_up = False
        seen_rest_up = False
        seen_going_down = False
        
        for i, state in enumerate(self.states):
            frame = self.frames[i]
            
            if state == 'going_up' and not in_rep:
                in_rep = True
                rep_start = frame
                seen_going_up = True
                seen_rest_up = False
                seen_going_down = False
            
            elif in_rep:
                if state == 'rest_up' and seen_going_up:
                    seen_rest_up = True
                elif state == 'going_down' and seen_rest_up:
                    seen_going_down = True
                elif state == 'rest_down' and seen_going_down:
                    reps.append((rep_start, frame))
                    in_rep = False
                    seen_going_up = False
                    seen_rest_up = False
                    seen_going_down = False
        
        return reps
