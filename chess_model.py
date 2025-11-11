import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import chess
import os

class ChessModel:
    """
    象棋深度学习模型类，使用TensorFlow实现策略-价值网络
    """
    def __init__(self, input_shape=(8, 8, 12), num_actions=4096, model_path=None):
        """
        初始化模型
        参数：
            input_shape: 输入形状，默认为(8, 8, 12)
            num_actions: 可能的动作数量，国际象棋中约有4096种可能的移动
            model_path: 预训练模型路径，如果提供则加载
        """
        self.input_shape = input_shape
        self.num_actions = num_actions
        self.model = self._build_model()
        
        if model_path and os.path.exists(model_path):
            try:
                self.model.load_weights(model_path)
                print(f"成功加载模型: {model_path}")
            except Exception as e:
                print(f"加载模型失败: {e}")
    
    def _build_model(self):
        """
        构建策略-价值网络模型
        使用卷积神经网络提取特征，然后分成两个头：策略头和价值头
        """
        # 输入层
        inputs = layers.Input(shape=self.input_shape)
        
        # 卷积层提取特征
        x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        
        # 残差块
        for _ in range(4):
            x = self._residual_block(x, 64)
        
        # 策略头 - 预测移动概率
        policy_head = layers.Conv2D(2, (1, 1), padding='same', activation='relu')(x)
        policy_head = layers.BatchNormalization()(policy_head)
        policy_head = layers.Flatten()(policy_head)
        policy_head = layers.Dense(self.num_actions, activation='softmax', name='policy')(policy_head)
        
        # 价值头 - 预测胜率
        value_head = layers.Conv2D(1, (1, 1), padding='same', activation='relu')(x)
        value_head = layers.BatchNormalization()(value_head)
        value_head = layers.Flatten()(value_head)
        value_head = layers.Dense(64, activation='relu')(value_head)
        value_head = layers.Dense(1, activation='tanh', name='value')(value_head)
        
        # 创建模型
        model = models.Model(inputs=inputs, outputs=[policy_head, value_head])
        
        # 编译模型
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss={'policy': 'categorical_crossentropy', 'value': 'mse'},
            loss_weights={'policy': 1.0, 'value': 0.5}
        )
        
        return model
    
    def _residual_block(self, x, filters):
        """
        创建残差块
        参数：
            x: 输入张量
            filters: 卷积滤波器数量
        返回：
            残差块输出
        """
        shortcut = x
        
        # 第一个卷积层
        x = layers.Conv2D(filters, (3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        # 第二个卷积层
        x = layers.Conv2D(filters, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # 残差连接
        x = layers.Add()([x, shortcut])
        x = layers.Activation('relu')(x)
        
        return x
    
    def predict(self, board_array):
        """
        使用模型预测最佳移动和胜率
        参数：
            board_array: 8x8x12的棋盘数组表示
        返回：
            policy: 移动概率分布
            value: 预测的胜率
        """
        # 确保输入形状正确
        if len(board_array.shape) == 3:
            board_array = np.expand_dims(board_array, axis=0)
        
        # 进行预测
        policy, value = self.model.predict(board_array, verbose=0)
        
        return policy[0], value[0][0]
    
    def train(self, X, y_targets, batch_size=64, epochs=1, verbose=0):
        """
        训练模型
        参数：
            X: 输入数据 (棋盘状态)
            y_targets: 目标数据，可以是tuple (policy_targets, value_targets) 或 dict
            batch_size: 批次大小
            epochs: 训练轮数
            verbose: 训练过程的详细程度
        返回：
            训练历史
        """
        # 处理不同格式的目标数据
        if isinstance(y_targets, tuple) and len(y_targets) == 2:
            # 如果是tuple格式 (policy_targets, value_targets)
            y_policy, y_value = y_targets
            targets = {
                'policy': y_policy,
                'value': y_value
            }
        else:
            # 假设已经是dict格式
            targets = y_targets
        
        # 训练模型
        history = self.model.fit(
            X, targets,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=0.1,
            shuffle=True,
            verbose=verbose
        )
        
        # 转换history为字典格式返回
        history_dict = {
            'loss': history.history.get('loss', [0])[-1],
            'policy_loss': history.history.get('policy_loss', [0])[-1],
            'value_loss': history.history.get('value_loss', [0])[-1]
        }
        
        return history_dict
    
    def save_model(self, path):
        """
        保存模型权重
        参数：
            path: 保存路径
        """
        try:
            self.model.save_weights(path)
            return True
        except Exception as e:
            print(f"保存模型权重失败: {e}")
            return False
    
    def save(self, path):
        """
        保存完整模型
        参数：
            path: 保存路径
        """
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # 保存整个模型
            self.model.save(path)
            print(f"模型已保存到: {path}")
            return True
        except Exception as e:
            print(f"保存模型失败: {e}")
            return False
    
    def uci_to_index(self, uci_move):
        """
        将UCI格式的移动转换为索引
        参数：
            uci_move: UCI格式的移动字符串 (如'e2e4')
        返回：
            index: 对应的索引
        """
        # 起始位置
        from_square = chess.parse_square(uci_move[:2])
        # 目标位置
        to_square = chess.parse_square(uci_move[2:4])
        
        # 计算索引 (8*8*8*8 = 4096 种可能的移动)
        index = from_square * 64 + to_square
        
        return index
    
    def index_to_uci(self, index):
        """
        将索引转换为UCI格式的移动
        参数：
            index: 移动索引
        返回：
            uci_move: UCI格式的移动字符串
        """
        # 计算起始位置和目标位置
        from_square = index // 64
        to_square = index % 64
        
        # 转换为UCI格式
        uci_move = chess.square_name(from_square) + chess.square_name(to_square)
        
        return uci_move
    
    def get_best_move(self, board_array, legal_moves):
        """
        根据当前棋盘状态和合法移动，获取最佳移动
        参数：
            board_array: 8x8x12的棋盘数组表示
            legal_moves: 合法移动的UCI字符串列表
        返回：
            best_move: 最佳移动的UCI字符串
            confidence: 最佳移动的置信度
        """
        # 获取所有可能移动的预测概率
        policy, value = self.predict(board_array)
        
        # 只考虑合法移动
        legal_move_indices = [self.uci_to_index(move) for move in legal_moves]
        legal_policy = [policy[i] for i in legal_move_indices]
        
        # 归一化合法移动的概率
        legal_policy_sum = sum(legal_policy)
        if legal_policy_sum > 0:
            legal_policy = [p / legal_policy_sum for p in legal_policy]
        else:
            # 如果所有概率都是0，则均匀分布
            legal_policy = [1.0 / len(legal_policy)] * len(legal_policy)
        
        # 选择概率最高的移动
        best_move_index = np.argmax(legal_policy)
        best_move = legal_moves[best_move_index]
        confidence = legal_policy[best_move_index]
        
        return best_move, confidence, value

class ChessModelTorch:
    """
    象棋深度学习模型类，使用PyTorch实现策略-价值网络（备用实现）
    """
    def __init__(self):
        # 这里可以实现PyTorch版本的模型
        # 由于代码量较大，这里只提供TensorFlow版本的完整实现
        pass