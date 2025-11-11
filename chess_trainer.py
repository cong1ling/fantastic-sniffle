import numpy as np
import os
import time
import random
import chess
from datetime import datetime

class ChessTrainer:
    """
    象棋训练器类，支持模型训练和自我对弈数据生成
    包含mock功能，即使没有tensorflow也能演示训练流程
    """
    def __init__(self, game_class, model, mcts_class, save_dir="./models"):
        """
        初始化训练器
        参数：
            game_class: ChessGame类
            model: ChessModel实例
            mcts_class: ChessMCTS类
            save_dir: 模型保存目录
        """
        self.game_class = game_class
        self.model = model
        self.mcts_class = mcts_class
        self.save_dir = save_dir
        
        # 初始化训练数据
        self.self_play_data = []
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 检查是否为mock模式
        self.is_mock_mode = not hasattr(model, 'train')
        if self.is_mock_mode:
            print("警告: 模型缺少训练功能，将使用模拟训练模式")
    
    def generate_self_play_data(self, num_games=10, num_simulations=100, temperature=1.0):
        """
        生成自我对弈数据
        参数：
            num_games: 生成游戏数量
            num_simulations: 每次移动的MCTS模拟次数
            temperature: 探索温度参数
        返回：
            自我对弈数据列表
        """
        game_data = []
        
        for game_idx in range(num_games):
            print(f"\n游戏 {game_idx+1}/{num_games} 开始...")
            
            # 创建新游戏
            game = self.game_class()
            game_moves = []
            game_positions = []
            game_policies = []
            
            move_count = 0
            max_moves = 100  # 防止无限循环
            
            while not game.is_game_over() and move_count < max_moves:
                move_count += 1
                player = "白方" if game.get_turn() == chess.WHITE else "黑方"
                print(f"  回合 {move_count}: {player} 思考中...")
                
                # 获取当前状态
                fen, board_array = game.get_state()
                game_positions.append(board_array)
                
                try:
                    # 创建MCTS实例，注意参数顺序：model在前，game在后
                    mcts = self.mcts_class(self.model, game, num_simulations=num_simulations)
                    
                    # 获取移动概率分布
                    move_probs = mcts.search(temperature=temperature)
                    
                    # 如果没有获取到概率分布，使用随机选择
                    if not move_probs:
                        legal_moves = game.get_legal_moves_uci()
                        if legal_moves:
                            move = random.choice(legal_moves)
                            move_probs = {move: 1.0}
                        else:
                            break
                    
                    # 根据概率分布选择移动
                    moves = list(move_probs.keys())
                    probs = list(move_probs.values())
                    move = np.random.choice(moves, p=probs)
                    
                    # 记录移动和策略
                    game_moves.append(move)
                    game_policies.append(move_probs)
                    
                    # 执行移动
                    success, reward, done = game.make_move(move)
                    
                    if success:
                        print(f"  {player} 移动: {move}")
                        if done:
                            break
                    else:
                        print(f"  无效移动: {move}")
                        break
                        
                except Exception as e:
                    print(f"  MCTS错误: {e}，使用随机移动")
                    # 使用随机移动
                    legal_moves = game.get_legal_moves_uci()
                    if legal_moves:
                        move = random.choice(legal_moves)
                        game_moves.append(move)
                        game_policies.append({move: 1.0})
                        game.make_move(move)
                    else:
                        break
            
            # 游戏结束，获取胜者
            winner = game.get_winner()
            game_outcome = winner  # 1: 白方胜, -1: 黑方胜, 0: 和棋
            
            # 记录游戏结果
            if game_outcome == 1:
                print(f"  游戏 {game_idx+1} 结束: 白方胜利!")
            elif game_outcome == -1:
                print(f"  游戏 {game_idx+1} 结束: 黑方胜利!")
            else:
                print(f"  游戏 {game_idx+1} 结束: 和棋!")
            
            # 为每个位置分配价值标签（基于最终结果）
            values = []
            current_player = chess.WHITE
            
            for i in range(len(game_positions)):
                # 价值取决于从该位置的玩家角度来看的最终结果
                if current_player == chess.WHITE:
                    values.append(game_outcome)
                else:
                    values.append(-game_outcome)
                # 切换玩家
                current_player = chess.BLACK if current_player == chess.WHITE else chess.WHITE
            
            # 将游戏数据添加到训练数据中
            game_data.extend(zip(game_positions, game_policies, values))
            self.self_play_data.extend(zip(game_positions, game_policies, values))
        
        print(f"\n自我对弈数据生成完成，共生成 {len(game_data)} 个训练样本")
        return game_data
    
    def prepare_training_data(self, game_data, batch_size=64):
        """
        准备训练数据
        参数：
            game_data: 游戏数据列表
            batch_size: 批次大小
        返回：
            训练数据生成器
        """
        # 打乱数据
        random.shuffle(game_data)
        
        # 创建批次
        for i in range(0, len(game_data), batch_size):
            batch = game_data[i:i+batch_size]
            if not batch:
                continue
            
            # 准备输入和目标
            inputs = []
            policy_targets = []
            value_targets = []
            
            for position, policy, value in batch:
                inputs.append(position)
                
                # 将策略字典转换为向量
                policy_vector = np.zeros(4096)  # 64x64移动空间
                for move, prob in policy.items():
                    try:
                        from_square = chess.parse_square(move[:2])
                        to_square = chess.parse_square(move[2:4])
                        index = from_square * 64 + to_square
                        policy_vector[index] = prob
                    except:
                        pass
                
                policy_targets.append(policy_vector)
                value_targets.append(value)
            
            # 转换为numpy数组
            inputs = np.array(inputs)
            policy_targets = np.array(policy_targets)
            value_targets = np.array(value_targets)
            
            yield inputs, policy_targets, value_targets
    
    def train_model(self, batch_size=64, epochs=5):
        """
        训练模型
        参数：
            batch_size: 批次大小
            epochs: 训练轮数
        返回：
            训练指标
        """
        if not self.self_play_data:
            print("错误: 没有训练数据，请先生成自我对弈数据")
            return None
        
        if self.is_mock_mode:
            # 模拟训练
            print(f"\n模拟训练模型，批次大小: {batch_size}，轮数: {epochs}")
            metrics = {'loss': 0.1, 'policy_loss': 0.05, 'value_loss': 0.05, 'accuracy': 0.6}
            
            for epoch in range(epochs):
                print(f"  轮次 {epoch+1}/{epochs}")
                # 模拟训练进度
                for i in range(0, len(self.self_play_data), batch_size):
                    progress = min((i + batch_size) / len(self.self_play_data) * 100, 100)
                    print(f"    进度: {progress:.1f}%", end='\r')
                    time.sleep(0.01)  # 模拟训练时间
                print()
                # 模拟损失下降
                metrics['loss'] *= 0.9
                metrics['policy_loss'] *= 0.9
                metrics['value_loss'] *= 0.9
                metrics['accuracy'] += 0.05
            
            print(f"\n模拟训练完成，最终指标: {metrics}")
            return metrics
        
        try:
            # 真实训练
            print(f"\n开始训练模型，批次大小: {batch_size}，轮数: {epochs}")
            all_metrics = []
            
            for epoch in range(epochs):
                print(f"  轮次 {epoch+1}/{epochs}")
                epoch_metrics = {'loss': 0, 'policy_loss': 0, 'value_loss': 0, 'batches': 0}
                
                # 使用数据生成器
                for i, (inputs, policy_targets, value_targets) in enumerate(
                    self.prepare_training_data(self.self_play_data, batch_size)):
                    
                    # 训练模型
                    metrics = self.model.train(
                        inputs,
                        (policy_targets, value_targets),
                        batch_size=batch_size,
                        epochs=1,
                        verbose=0
                    )
                    
                    # 累计指标
                    epoch_metrics['loss'] += metrics.get('loss', 0)
                    epoch_metrics['policy_loss'] += metrics.get('policy_loss', 0)
                    epoch_metrics['value_loss'] += metrics.get('value_loss', 0)
                    epoch_metrics['batches'] += 1
                    
                    # 显示进度
                    progress = min((i + 1) * batch_size / len(self.self_play_data) * 100, 100)
                    print(f"    进度: {progress:.1f}%", end='\r')
                
                # 计算平均指标
                if epoch_metrics['batches'] > 0:
                    epoch_metrics['loss'] /= epoch_metrics['batches']
                    epoch_metrics['policy_loss'] /= epoch_metrics['batches']
                    epoch_metrics['value_loss'] /= epoch_metrics['batches']
                
                print(f"    损失: {epoch_metrics['loss']:.4f}, 策略损失: {epoch_metrics['policy_loss']:.4f}, \\n    价值损失: {epoch_metrics['value_loss']:.4f}")
                all_metrics.append(epoch_metrics)
            
            # 返回最后一轮的指标
            return all_metrics[-1]
            
        except Exception as e:
            print(f"训练错误: {e}")
            # 切换到模拟模式
            self.is_mock_mode = True
            print("切换到模拟训练模式")
            return self.train_model(batch_size, epochs)
    
    def evaluate_model(self, num_games=10, num_simulations=100):
        """
        评估模型性能
        参数：
            num_games: 评估游戏数量
            num_simulations: 每次移动的MCTS模拟次数
        返回：
            胜率统计字典
        """
        print(f"\n评估模型性能，共进行 {num_games} 局游戏")
        
        results = {'white': 0, 'black': 0, 'draw': 0}
        
        for game_idx in range(num_games):
            print(f"  游戏 {game_idx+1}/{num_games}")
            
            # 创建新游戏
            game = self.game_class()
            
            move_count = 0
            max_moves = 100
            
            while not game.is_game_over() and move_count < max_moves:
                move_count += 1
                player = "白方" if game.get_turn() == chess.WHITE else "黑方"
                
                try:
                    # 创建MCTS实例
                    mcts = self.mcts_class(self.model, game, num_simulations=num_simulations)
                    
                    # 获取最佳移动（确定性高）
                    move = mcts.get_action(temperature=0.1)
                    
                    if not move:
                        # 如果没有获取到移动，使用随机移动
                        legal_moves = game.get_legal_moves_uci()
                        if legal_moves:
                            move = random.choice(legal_moves)
                        else:
                            break
                    
                    # 执行移动
                    success, reward, done = game.make_move(move)
                    
                    if not success:
                        print(f"  无效移动: {move}")
                        break
                        
                except Exception as e:
                    print(f"  评估过程错误: {e}，使用随机移动")
                    # 使用随机移动
                    legal_moves = game.get_legal_moves_uci()
                    if legal_moves:
                        move = random.choice(legal_moves)
                        game.make_move(move)
                    else:
                        break
            
            # 游戏结束，统计结果
            winner = game.get_winner()
            if winner == 1:
                results['white'] += 1
                print(f"  结果: 白方胜利")
            elif winner == -1:
                results['black'] += 1
                print(f"  结果: 黑方胜利")
            else:
                results['draw'] += 1
                print(f"  结果: 和棋")
        
        # 计算百分比
        total = num_games
        win_rate = {
            'white': results['white'] / total,
            'black': results['black'] / total,
            'draw': results['draw'] / total
        }
        
        return win_rate
    
    def save_model(self, model_path):
        """
        保存模型
        参数：
            model_path: 模型文件路径
        """
        if self.is_mock_mode:
            # 模拟保存
            print(f"  模拟保存模型到: {model_path}")
            # 创建一个空文件作为模拟
            with open(model_path, 'w') as f:
                f.write(f"Mock Chess Model\nSaved at: {datetime.now()}")
            return True
        
        try:
            # 真实保存
            if hasattr(self.model, 'save'):
                self.model.save(model_path)
                print(f"  模型已保存到: {model_path}")
                return True
            else:
                print(f"  错误: 模型没有save方法")
                # 模拟保存
                self.is_mock_mode = True
                return self.save_model(model_path)
        except Exception as e:
            print(f"  保存模型错误: {e}")
            # 切换到模拟模式
            self.is_mock_mode = True
            return self.save_model(model_path)
    
    def load_data(self, data_path):
        """
        加载训练数据
        参数：
            data_path: 数据文件路径
        """
        try:
            data = np.load(data_path, allow_pickle=True)
            self.self_play_data.extend(data)
            print(f"已加载 {len(data)} 个训练样本")
            return True
        except Exception as e:
            print(f"加载数据错误: {e}")
            return False
    
    def save_data(self, data_path):
        """
        保存训练数据
        参数：
            data_path: 数据文件路径
        """
        try:
            np.save(data_path, self.self_play_data)
            print(f"已保存 {len(self.self_play_data)} 个训练样本到: {data_path}")
            return True
        except Exception as e:
            print(f"保存数据错误: {e}")
            return False
    
    def run_training_cycle(self, cycles=10, games_per_cycle=10, batch_size=64, epochs=5,
                          num_simulations=100, temperature=1.0, eval_games=5):
        """
        运行完整训练周期
        参数：
            cycles: 训练周期数
            games_per_cycle: 每个周期的自我对弈游戏数
            batch_size: 训练批次大小
            epochs: 每个周期的训练轮数
            num_simulations: 每次移动的MCTS模拟次数
            temperature: 探索温度参数
            eval_games: 每个周期的评估游戏数
        """
        for cycle in range(cycles):
            print(f"\n======== 训练周期 {cycle+1}/{cycles} ========")
            
            # 生成自我对弈数据
            print(f"阶段1: 生成自我对弈数据 ({games_per_cycle}局游戏)")
            self.generate_self_play_data(
                num_games=games_per_cycle,
                num_simulations=num_simulations,
                temperature=temperature
            )
            
            # 训练模型
            print(f"\n阶段2: 训练模型 ({epochs}轮)")
            self.train_model(batch_size=batch_size, epochs=epochs)
            
            # 保存模型
            model_path = os.path.join(self.save_dir, f"chess_model_cycle_{cycle+1}.h5")
            print(f"\n阶段3: 保存模型")
            self.save_model(model_path)
            
            # 评估模型
            print(f"\n阶段4: 评估模型 ({eval_games}局游戏)")
            win_rate = self.evaluate_model(
                num_games=eval_games,
                num_simulations=num_simulations
            )
            
            print(f"\n周期 {cycle+1} 评估结果:")
            print(f"白方胜率: {win_rate['white']:.2%}")
            print(f"黑方胜率: {win_rate['black']:.2%}")
            print(f"和棋率: {win_rate['draw']:.2%}")
        
        print("\n所有训练周期完成!")

# 测试函数
def test_trainer():
    """
    测试训练器功能
    """
    # 创建mock类用于测试
    class MockGame:
        def __init__(self):
            self.board = chess.Board()
            self.move_count = 0
        
        def get_state(self):
            return self.board.fen(), np.zeros((8, 8, 12))
        
        def set_fen(self, fen):
            self.board.set_fen(fen)
            return True
        
        def get_fen(self):
            return self.board.fen()
        
        def make_move(self, move):
            try:
                self.board.push_uci(move)
                self.move_count += 1
                done = self.is_game_over()
                reward = 1 if done else 0
                return True, reward, done
            except:
                return False, 0, False
        
        def get_legal_moves_uci(self):
            return [move.uci() for move in self.board.legal_moves]
        
        def is_game_over(self):
            return self.board.is_game_over() or self.move_count >= 50
        
        def get_winner(self):
            if self.board.is_checkmate():
                return 1 if self.board.turn == chess.BLACK else -1
            return 0
        
        def get_turn(self):
            return self.board.turn
    
    class MockModel:
        def __init__(self, model_path=None):
            self.model_path = model_path
        
        def predict(self, board_array):
            # 返回随机策略和价值
            policy = np.random.rand(4096)
            policy /= np.sum(policy)
            value = np.random.uniform(-1, 1)
            return policy, value
    
    class MockMCTS:
        def __init__(self, model, game, num_simulations=100):
            self.model = model
            self.game = game
            self.num_simulations = num_simulations
        
        def search(self, temperature=1.0):
            # 返回随机策略
            legal_moves = self.game.get_legal_moves_uci()
            if legal_moves:
                # 模拟MCTS概率分布
                probs = np.random.rand(len(legal_moves)) ** (1 / temperature)
                probs /= np.sum(probs)
                return dict(zip(legal_moves, probs))
            return {}
        
        def get_action(self, temperature=1.0):
            move_probs = self.search(temperature)
            if move_probs:
                moves = list(move_probs.keys())
                probs = list(move_probs.values())
                return np.random.choice(moves, p=probs)
            return None
    
    # 创建训练器
    trainer = ChessTrainer(MockGame, MockModel(), MockMCTS)
    
    # 运行一个简单的训练周期
    trainer.run_training_cycle(
        cycles=1,
        games_per_cycle=2,
        batch_size=4,
        epochs=2,
        num_simulations=20,
        eval_games=2
    )
    
    print("\n训练器测试完成!")

# 如果直接运行此文件，执行测试
if __name__ == "__main__":
    test_trainer()