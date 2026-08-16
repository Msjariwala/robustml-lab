from dataclasses import dataclass, field
import uuid

@dataclass
class Experiment:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8].upper())
    timestamp: str = field(default_factory=lambda: __import__('datetime').datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    dataset_name: str = ""
    preprocessing_config: dict = field(default_factory=dict)
    random_seed: int = 42
    model_name: str = ""
    model_config: dict = field(default_factory=dict)
    clean_metrics: dict = field(default_factory=dict)
    
    attack_name: str = ""
    attack_config: dict = field(default_factory=dict)
    attack_metrics: dict = None
    
    defense_name: str = ""
    defense_config: dict = field(default_factory=dict)
    defense_metrics: dict = None
    
    def calculate_comparisons(self):
        comparisons = {}
        if self.clean_metrics and self.attack_metrics:
            clean_acc = self.clean_metrics.get('accuracy', 0.0)
            adv_acc = self.attack_metrics.get('accuracy', 0.0)
            comparisons['accuracy_drop'] = (clean_acc - adv_acc) * 100
            
            if self.defense_metrics:
                def_acc = self.defense_metrics.get('accuracy', 0.0)
                lost = clean_acc - adv_acc
                if lost > 0:
                    recovered = def_acc - adv_acc
                    comparisons['robustness_recovery'] = (recovered / lost) * 100
                else:
                    comparisons['robustness_recovery'] = 0.0
        return comparisons
        
    def status(self):
        if self.defense_metrics is not None:
            return "Completed"
        elif self.attack_metrics is not None:
            return "Attacked"
        else:
            return "Baseline"
            
    def to_dict(self):
        cat = "Poisoning" if str(self.attack_name).startswith("Poisoning") else "Evasion" if self.attack_name else ""
        
        if self.attack_metrics:
            acc_drop = self.clean_metrics.get('accuracy', 0) - self.attack_metrics.get('accuracy', 0)
            f1_drop = self.clean_metrics.get('f1', 0) - self.attack_metrics.get('f1', 0)
        if self.defense_metrics and self.attack_metrics:
            recovery = self.defense_metrics.get('accuracy', 0) - self.attack_metrics.get('accuracy', 0)
            
        return {
            "ID": f"EXP-{self.id}",
            "Attack Category": cat,
            "Attack Name": self.attack_name,
            "Model": self.model_name,
            "Defense": self.defense_name,
            "Dataset": self.dataset_name,
            "Status": self.status(),
            "Clean Acc": self.clean_metrics.get('accuracy') if self.clean_metrics else None,
            "Attack Acc": self.attack_metrics.get('accuracy') if self.attack_metrics else None,
            "Defense Acc": self.defense_metrics.get('accuracy') if self.defense_metrics else None,
            "Acc Drop": acc_drop,
            "F1 Drop": f1_drop,
            "Recovery": recovery,
            "Defense Time": self.defense_metrics.get('defense_time') if self.defense_metrics else None
        }
