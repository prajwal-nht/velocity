
import csv
from typing import Dict, List, Tuple


class GroundTruthParser:
    
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.frames = []
        self.states = []
        
    def load(self) -> None:
        """Load CSV file and parse frame states."""
        with open(self.csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.frames.append(int(row['Frame']))
                self.states.append(row['Tag'])
    
    def count_reps(self) -> int:
      
        rep_count = 0
        prev_state = None
        
        for state in self.states:
            if state in ['unlabelled', 'positioning']:
                continue
        
           
            if prev_state == 'going_up' and state == 'going_down':
                rep_count += 1
            
            if state in ['going_up', 'going_down']:
                prev_state = state
        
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
