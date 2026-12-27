/**
 * safeshield_node.cpp —— ROS2 (Humble / Jazzy) 50Hz 实时安全护栏节点模板
 *
 * 订阅：
 *   /e2e/nominal_accel  (geometry_msgs/Vector3: x=ax_nom, y=ay_nom)
 *   /ego/twist          (geometry_msgs/Twist)
 * 发布：
 *   /control/safe_accel (geometry_msgs/Vector3: x=ax_safe, y=ay_safe, z=intervention_norm)
 *
 * 编译方式（Ubuntu + ROS2）：
 *   cmake -B build -DBUILD_ROS2_NODE=ON && cmake --build build
 */

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include "safeshield/robust_cbf_shield.hpp"

class SafeShieldNode : public rclcpp::Node {
public:
    SafeShieldNode() : Node("safeshield_e2e_node") {
        delay_sec_ = this->declare_parameter<double>("system_delay_sec", 0.15);
        pub_safe_ = this->create_publisher<geometry_msgs::msg::Vector3>("/control/safe_accel", 10);
        sub_nom_ = this->create_subscription<geometry_msgs::msg::Vector3>(
            "/e2e/nominal_accel", 10,
            std::bind(&SafeShieldNode::on_nominal_cmd, this, std::placeholders::_1));
        sub_twist_ = this->create_subscription<geometry_msgs::msg::Twist>(
            "/ego/twist", 10,
            std::bind(&SafeShieldNode::on_ego_twist, this, std::placeholders::_1));
        RCLCPP_INFO(this->get_logger(), "SafeShield-E2E C++17 Node ready (delay=%.3fs)", delay_sec_);
    }

private:
    void on_ego_twist(const geometry_msgs::msg::Twist::SharedPtr msg) {
        ego_.vx = msg->linear.x;
        ego_.vy = msg->linear.y;
    }

    void on_nominal_cmd(const geometry_msgs::msg::Vector3::SharedPtr msg) {
        auto out = shield_.filter(ego_, agents_, road_, {msg->x, msg->y}, delay_sec_);
        geometry_msgs::msg::Vector3 safe_msg;
        safe_msg.x = out.u_safe[0];
        safe_msg.y = out.u_safe[1];
        safe_msg.z = out.intervention;
        pub_safe_->publish(safe_msg);
    }

    safeshield::RobustCBFShield shield_;
    safeshield::EgoState ego_{};
    safeshield::RoadBounds road_{};
    std::vector<safeshield::AgentState> agents_;
    double delay_sec_{0.15};
    rclcpp::Publisher<geometry_msgs::msg::Vector3>::SharedPtr pub_safe_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr sub_nom_;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr sub_twist_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<SafeShieldNode>());
    rclcpp::shutdown();
    return 0;
}
