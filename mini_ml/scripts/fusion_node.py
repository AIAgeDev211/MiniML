import rclpy
from rclpy.node import Node
from metroml_msgs.msg import DetectedObject, DetectedObjectArrayStamped
import message_filters
import numpy as np
import math

class FusionNode(Node):
    def __init__(self):
        super().__init__('fusion_node')
        
        # Subscriptions
        self.rules_sub = message_filters.Subscriber(self, DetectedObjectArrayStamped, '/metroml/detected_objects')
        self.hybrid_sub = message_filters.Subscriber(self, DetectedObjectArrayStamped, '/metroml/hybrid/detections')
        
        # Approximate Synchronizer: Hybrid inference might take a few frames
        self.ts = message_filters.ApproximateTimeSynchronizer([self.rules_sub, self.hybrid_sub], 20, 0.5)
        self.ts.registerCallback(self.callback)
        
        # Publisher
        self.fused_pub = self.create_publisher(DetectedObjectArrayStamped, '/metroml/fused_objects', 10)
        
        self.get_logger().info("Fusion Node (Rules + DL) started.")

    def platt_scaling(self, score, source):
        """
        Normalizes Rule-based residuals and DL Sigmoid scores into a shared space.
        """
        if source == DetectedObject.SOURCE_RULES:
            # Rules are more deterministic but can be overconfident geometrically
            return score * 0.85
        # DL scores (Sigmoid) are treated as more reliable if high
        return score

    def callback(self, rules_msg, hybrid_msg):
        fused_msg = DetectedObjectArrayStamped()
        fused_msg.header = rules_msg.header
        
        rule_objects = rules_msg.objects
        dl_objects = hybrid_msg.objects
        
        fused_objects = []
        
        for robj in rule_objects:
            # If this rule object was tagged for DL refinement
            if robj.dl_trigger_reason != DetectedObject.TRIGGER_NONE:
                # Look for matching DL object
                # Since DL input was re-centered at robj.pose, 
                # matched_dl.pose is relative to robj.pose
                matched_dl = None
                best_dl_score = -1.0
                
                for dlobj in dl_objects:
                    # DL objects are expected to be near (0,0,0) in the local cluster frame
                    # We check if it's a valid detection (high score)
                    dist_from_center = math.sqrt(dlobj.pose.position.x**2 + dlobj.pose.position.y**2)
                    if dist_from_center < 1.5: # Should be close to re-centered origin
                        if dlobj.score > best_dl_score:
                            best_dl_score = dlobj.score
                            matched_dl = dlobj
                
                if matched_dl and matched_dl.score > 0.4:
                    # Fusion Logic: Upgrade or Refine
                    robj.label = matched_dl.label
                    robj.score = self.platt_scaling(matched_dl.score, DetectedObject.SOURCE_DEEP_LEARNING)
                    robj.source = DetectedObject.SOURCE_FUSED
                    
                    # Optional: Refine position using DL offset
                    robj.pose.position.x += matched_dl.pose.position.x
                    robj.pose.position.y += matched_dl.pose.position.y
                    robj.pose.position.z += matched_dl.pose.position.z
                    
                    # Refine scale
                    robj.scale = matched_dl.scale
                else:
                    # DL didn't provide a high-confidence alternative, keep rules but normalize
                    robj.score = self.platt_scaling(robj.score, DetectedObject.SOURCE_RULES)
            else:
                # High confidence rule object, just normalize
                robj.score = self.platt_scaling(robj.score, DetectedObject.SOURCE_RULES)
            
            fused_objects.append(robj)
        
        fused_msg.objects = fused_objects
        self.fused_pub.publish(fused_msg)

def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
