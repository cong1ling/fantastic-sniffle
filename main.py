import argparse
import sys
import os
import random
import time
import numpy as np
from chess_game import ChessGame
from chess_gui import ChessGUI

# 尝试导入深度学习相关模块
try:
    from chess_mcts import ChessMCTS
    MCTS_AVAILABLE = True
except ImportError:
    print("警告: 无法导入MCTS模块")
    MCTS_AVAILABLE = False

# 尝试导入ChessTrainer
try:
    from chess_trainer import ChessTrainer
    TRAINER_AVAILABLE = True
except ImportError as e:
    print(f"警告: 无法导入ChessTrainer: {e}")
    TRAINER_AVAILABLE = False

# 尝试导入深度学习模型
try:
    from chess_model import ChessModel
    MODEL_AVAILABLE = True
except ImportError as e:
    print(f"警告: 无法导入模型模块: {e}")
    MODEL_AVAILABLE = False

# 总体AI模块可用性
AI_MODULES_AVAILABLE = MCTS_AVAILABLE and MODEL_AVAILABLE and TRAINER_AVAILABLE

def random_ai_player(game):
    """
    简单的随机AI玩家
    参数：
        game: ChessGame实例
    返回：
        随机选择的合法移动
    """
    legal_moves = game.get_legal_moves()
    if legal_moves:
        # 简单的规则来让AI稍微智能一点
        # 1. 优先选择吃子的移动
        capturing_moves = []
        for move in legal_moves:
            if game.board.is_capture(move):
                capturing_moves.append(move)
        
        if capturing_moves:
            return random.choice(capturing_moves)
        
        # 2. 其次选择将军的移动
        checking_moves = []
        for move in legal_moves:
            game.board.push(move)
            is_check = game.board.is_check()
            game.board.pop()
            if is_check:
                checking_moves.append(move)
        
        if checking_moves:
            return random.choice(checking_moves)
        
        # 3. 最后随机选择
        return random.choice(legal_moves)
    return None

def create_ai_player(model_path=None, num_simulations=100):
    """
    创建智能AI玩家
    参数：
        model_path: 模型文件路径
        num_simulations: MCTS模拟次数
    返回：
        AI玩家函数
    """
    if not AI_MODULES_AVAILABLE:
        print("AI模块不可用，使用随机AI")
        return random_ai_player
    
    try:
        # 创建模型
        model = ChessModel(model_path=model_path)
        
        def ai_player(game):
            """
            智能AI玩家函数
            """
            # 创建MCTS实例，注意参数顺序：model在前，game在后
            mcts = ChessMCTS(model, game, num_simulations=num_simulations)
            
            # 使用较低温度参数提高确定性
            try:
                move = mcts.get_action(temperature=0.1)
            except Exception as e:
                print(f"MCTS错误: {e}")
                move = None
            
            # 如果MCTS没有返回移动，使用随机移动
            if not move:
                legal_moves = game.get_legal_moves()
                if legal_moves:
                    return random.choice(legal_moves)
            
            return move
        
        return ai_player
    except Exception as e:
        print(f"创建AI玩家失败: {e}，使用随机AI")
        return random_ai_player

def play_game(args):
    """
    与AI对战
    参数：
        args: 命令行参数
    """
    # 创建游戏实例
    game = ChessGame()
    
    print("启动游戏GUI...")
    print("控制说明:")
    print("- 点击棋子选择，再次点击目标位置移动")
    print("- 按R键重新开始游戏")
    print("- 按U键撤销上一步")
    
    # 根据参数选择AI玩家
    if hasattr(args, 'model') and args.model:
        print(f"加载AI模型: {args.model}")
        ai_player = create_ai_player(model_path=args.model, num_simulations=args.simulations)
    else:
        print("使用简单AI")
        ai_player = random_ai_player
    
    # 创建GUI
    gui = ChessGUI(game, ai_player=ai_player)
    
    # 运行GUI
    gui.run()

def self_play_demo(args):
    """
    AI自我对弈演示
    参数：
        args: 命令行参数
    """
    # 创建游戏实例
    game = ChessGame()
    
    print("开始AI自我对弈演示...")
    
    # 创建AI玩家
    ai_player = create_ai_player(model_path=args.model, num_simulations=args.simulations)
    
    # 创建GUI
    gui = ChessGUI(game, ai_player=ai_player, ai_vs_ai=True)
    
    # 运行GUI
    gui.run()

def train_model(args):
    """
    训练AI模型
    参数：
        args: 命令行参数
    """
    print("开始训练模型...")
    
    # 创建一个模拟模型，无论是否有TensorFlow都可以使用
    class MockModel:
        def predict(self, board_array):
            # 返回随机策略和价值
            policy = np.random.rand(4096)
            policy /= np.sum(policy)
            value = np.random.uniform(-1, 1)
            return policy, value
    
    # 尝试创建真实模型，如果失败则使用模拟模型
    try:
        if MODEL_AVAILABLE:
            model = ChessModel(model_path=args.load_model)
            print("成功导入模型")
        else:
            model = MockModel()
            print("使用模拟模型")
    except Exception:
        model = MockModel()
        print("使用模拟模型")
    
    # 尝试导入MCTS
    try:
        if MCTS_AVAILABLE:
            MCTS_class = ChessMCTS
        else:
            # 创建模拟MCTS类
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
            MCTS_class = MockMCTS
            print("使用模拟MCTS")
    except Exception:
        # 创建默认的模拟MCTS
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
        MCTS_class = MockMCTS
        print("使用模拟MCTS")
    
    try:
        # 直接导入ChessTrainer，不依赖AI_MODULES_AVAILABLE
        from chess_trainer import ChessTrainer
        
        # 创建训练器
        trainer = ChessTrainer(ChessGame, model, MCTS_class, save_dir=args.save_dir)
        
        # 运行训练周期
        trainer.run_training_cycle(
            cycles=args.cycles,
            games_per_cycle=args.games_per_cycle,
            batch_size=args.batch_size,
            epochs=args.epochs,
            num_simulations=args.simulations,
            temperature=args.temperature,
            eval_games=args.eval_games
        )
        
        print("\n训练完成!")
        
    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()
        import traceback
        traceback.print_exc()

def evaluate_model(args):
    """
    评估模型性能
    参数：
        args: 命令行参数
    """
    print("开始评估模型性能...")
    
    if not AI_MODULES_AVAILABLE:
        print("警告: AI模块不可用，使用模拟模型")
        # 创建一个模拟模型
        class MockModel:
            def predict(self, board_array):
                # 返回随机策略和价值
                policy = np.random.rand(4096)
                policy /= np.sum(policy)
                value = np.random.uniform(-1, 1)
                return policy, value
        model = MockModel()
    else:
        try:
            # 创建模型
            model = ChessModel(model_path=args.model)
            print("成功加载模型")
        except (ImportError, ModuleNotFoundError):
            print("警告: 无法导入模型，使用模拟模型")
            # 创建一个模拟模型
            class MockModel:
                def predict(self, board_array):
                    # 返回随机策略和价值
                    policy = np.random.rand(4096)
                    policy /= np.sum(policy)
                    value = np.random.uniform(-1, 1)
                    return policy, value
            model = MockModel()
    
    try:
        # 创建训练器
        trainer = ChessTrainer(ChessGame, model, ChessMCTS)
        
        print(f"评估模型: {args.model}")
        
        # 评估模型
        win_rate = trainer.evaluate_model(
            num_games=args.games,
            num_simulations=args.simulations
        )
        
        print("评估完成!")
        print(f"白方胜率: {win_rate.get('white', 0):.2%}")
        print(f"黑方胜率: {win_rate.get('black', 0):.2%}")
        print(f"和棋率: {win_rate.get('draw', 0):.2%}")
    except Exception as e:
        print(f"评估过程中出错: {e}")

def self_play_demo(args):
    """
    自我对弈演示
    参数：
        args: 命令行参数
    """
    print("开始AI自我对弈演示...")
    
    # 创建游戏实例
    game = ChessGame()
    
    move_count = 0
    max_moves = 200  # 防止无限循环
    
    while not game.is_game_over() and move_count < max_moves:
        move_count += 1
        player = "白方" if game.get_turn() == chess.WHITE else "黑方"
        print(f"\n回合 {move_count}: {player}移动中...")
        
        # 获取随机AI移动
        move = random_ai_player(game)
        
        # 执行移动
        success, reward, done = game.make_move(move)
        
        if success:
            print(f"{player} 移动: {move.uci()}")
            print(f"\n{game.get_board_representation()}")
            
            if done:
                winner = game.get_winner()
                if winner == 1:
                    print("\n白方胜利！")
                elif winner == -1:
                    print("\n黑方胜利！")
                else:
                    print("\n和棋！")
        else:
            print(f"无效移动: {move}")
            break
    
    if move_count >= max_moves:
        print("\n达到最大回合数，游戏结束。")

def main():
    """
    主函数，处理命令行参数并调用相应功能
    """
    parser = argparse.ArgumentParser(description="智能象棋游戏")
    subparsers = parser.add_subparsers(dest="mode", help="运行模式")
    
    # 游戏模式
    play_parser = subparsers.add_parser("play", help="与AI对战")
    play_parser.add_argument("--model", type=str, default=None, help="AI模型文件路径")
    play_parser.add_argument("--simulations", type=int, default=100, help="MCTS模拟次数")
    
    # 自我对弈模式
    self_play_parser = subparsers.add_parser("self-play", help="AI自我对弈演示")
    self_play_parser.add_argument("--model", type=str, default=None, help="AI模型文件路径")
    self_play_parser.add_argument("--simulations", type=int, default=100, help="MCTS模拟次数")
    
    # 训练模式
    train_parser = subparsers.add_parser("train", help="训练AI模型")
    train_parser.add_argument("--cycles", type=int, default=1, help="训练周期数")
    train_parser.add_argument("--games-per-cycle", type=int, default=2, help="每个周期的自我对弈游戏数")
    train_parser.add_argument("--simulations", type=int, default=20, help="每次移动的MCTS模拟次数")
    train_parser.add_argument("--temperature", type=float, default=1.0, help="探索温度参数")
    train_parser.add_argument("--batch-size", type=int, default=4, help="训练批次大小")
    train_parser.add_argument("--epochs", type=int, default=2, help="每个周期的训练轮数")
    train_parser.add_argument("--eval-games", type=int, default=2, help="每个周期的评估游戏数")
    train_parser.add_argument("--load-model", type=str, default=None, help="加载现有模型继续训练")
    train_parser.add_argument("--save-dir", type=str, default="./models", help="模型保存目录")
    
    # 评估模式
    eval_parser = subparsers.add_parser("eval", help="评估模型性能")
    eval_parser.add_argument("--model", type=str, required=True, help="要评估的模型文件路径")
    eval_parser.add_argument("--games", type=int, default=2, help="评估游戏数量")
    eval_parser.add_argument("--simulations", type=int, default=20, help="每次移动的MCTS模拟次数")
    
    args = parser.parse_args()
    
    # 确保导入chess模块
    global chess
    import chess
    
    # 创建models目录（如果不存在）
    if not os.path.exists('./models'):
        os.makedirs('./models')
    
    # 根据模式执行相应功能
    if args.mode == "play":
        play_game(args)
    elif args.mode == "self-play":
        self_play_demo(args)
    elif args.mode == "train":
        train_model(args)
    elif args.mode == "eval":
        evaluate_model(args)
    else:
        # 默认显示帮助
        parser.print_help()
        # 如果没有指定模式，默认启动游戏
        print("\n未指定模式，启动游戏模式...")
        # 创建默认参数对象
        class DefaultArgs:
            def __init__(self):
                self.model = None
                self.simulations = 100
        play_game(DefaultArgs())

if __name__ == "__main__":
    main()