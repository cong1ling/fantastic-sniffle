import numpy as np
import math
import time
import chess  # 移到开头导入

class MCTSNode:
    """
    蒙特卡洛树搜索节点类
    """
    def __init__(self, game, parent=None, move=None):
        """
        初始化节点
        参数：
            game: ChessGame实例
            parent: 父节点
            move: 导致当前状态的移动
        """
        self.game = game  # 游戏状态
        self.parent = parent  # 父节点
        self.move = move  # 导致当前状态的移动
        self.children = []  # 子节点
        self.visits = 0  # 访问次数
        self.value = 0  # 累积价值
        self.prior = 0  # 先验概率 (从模型获得)
        self.untried_moves = game.get_legal_moves_uci()  # 未尝试的移动
    
    def select(self, c_puct=1.0):
        """
        使用PUCT公式选择最佳子节点
        参数：
            c_puct: 探索参数
        返回：
            最佳子节点
        """
        best_score = -float('inf')
        best_child = None
        
        for child in self.children:
            # 计算PUCT分数
            if child.visits == 0:
                # 未访问过的节点有无限大的分数，优先探索
                score = float('inf')
            else:
                # 计算平均价值
                q_value = child.value / child.visits
                # 计算PUCT分数
                u_value = c_puct * child.prior * math.sqrt(self.visits) / (1 + child.visits)
                score = q_value + u_value
            
            if score > best_score:
                best_score = score
                best_child = child
        
        return best_child
    
    def expand(self, policy):
        """
        扩展节点，创建一个新的子节点
        参数：
            policy: 从模型获得的策略概率分布
        返回：
            新创建的子节点
        """
        if not self.untried_moves:
            return None
        
        # 选择一个未尝试的移动
        move = self.untried_moves.pop()
        
        # 创建新的游戏状态
        new_game = self.game.__class__()  # 创建新的游戏实例
        new_game.set_fen(self.game.get_fen())  # 复制当前状态
        new_game.make_move(move)  # 执行移动
        
        # 创建子节点
        child_node = MCTSNode(new_game, self, move)
        
        # 设置先验概率
        try:
            from_square = chess.parse_square(move[:2])
            to_square = chess.parse_square(move[2:4])
            index = from_square * 64 + to_square
            child_node.prior = policy[index]
        except:
            child_node.prior = 1.0 / len(self.untried_moves) if self.untried_moves else 1.0
        
        # 添加到子节点列表
        self.children.append(child_node)
        
        return child_node
    
    def backpropagate(self, value):
        """
        反向传播价值到父节点
        参数：
            value: 模拟结束后的价值
        """
        self.visits += 1
        self.value += value
        
        # 递归传播到父节点，注意价值需要翻转
        if self.parent:
            self.parent.backpropagate(-value)

class ChessMCTS:
    """
    象棋蒙特卡洛树搜索类，支持训练器接口
    """
    def __init__(self, model, game, num_simulations=1000, c_puct=1.0):
        """
        初始化MCTS
        参数：
            model: ChessModel实例
            game: ChessGame实例
            num_simulations: 模拟次数
            c_puct: 探索参数
        """
        # 注意参数顺序调整为model在前，与训练器一致
        self.model = model
        self.game = game
        self.num_simulations = num_simulations
        self.c_puct = c_puct
    
    def _heuristic_evaluate(self, board):
        """
        启发式评估函数，快速评估棋盘状态
        参数：
            board: chess.Board对象
        返回：
            评估值（-1到1之间）
        """
        # 检查游戏是否已结束
        if board.is_checkmate():
            return 1.0 if board.turn == chess.BLACK else -1.0
        elif board.is_stalemate() or board.is_insufficient_material():
            return 0.0
        
        # 简单的子力评估
        piece_values = {
            chess.PAWN: 1,
            chess.KNIGHT: 3,
            chess.BISHOP: 3,
            chess.ROOK: 5,
            chess.QUEEN: 9,
            chess.KING: 0
        }
        
        evaluation = 0
        for square, piece in board.piece_map().items():
            value = piece_values[piece.piece_type]
            if piece.color == chess.WHITE:
                evaluation += value
            else:
                evaluation -= value
        
        # 归一化到-1到1范围
        max_material = 39  # 所有棋子价值总和
        normalized_eval = evaluation / max_material
        
        return max(-1.0, min(1.0, normalized_eval))
    
    def search(self, board_array=None, num_simulations=None, temperature=1.0, fen=None):
        """
        执行蒙特卡洛树搜索，支持多种参数形式
        参数：
            board_array: 棋盘数组表示
            num_simulations: 模拟次数
            temperature: 探索温度参数
            fen: FEN字符串
        返回：
            移动概率分布字典 {move: probability}
        """
        # 兼容训练器接口，支持board_array参数
        if board_array is not None:
            # 我们将使用当前游戏状态，因为board_array已经是从游戏中获取的
            pass
        
        # 设置模拟次数
        if num_simulations is None:
            num_simulations = self.num_simulations
        
        # 保存当前游戏状态
        current_fen = self.game.get_fen()
        
        # 如果提供了FEN，设置游戏状态
        if fen:
            self.game.set_fen(fen)
        
        # 创建根节点
        root = MCTSNode(self.game)
        
        # 执行模拟
        for _ in range(num_simulations):
            node = root
            
            # 选择阶段
            while node.untried_moves == [] and node.children:
                node = node.select(self.c_puct)
            
            # 检查是否为终局状态
            if node.game.is_game_over():
                # 游戏结束，直接评估
                winner = node.game.get_winner()
                value = winner
                node.backpropagate(-value)
                continue
            
            # 扩展阶段
            board_fen, board_array = node.game.get_state()
            try:
                # 使用模型预测
                policy, value = self.model.predict(board_array)
            except Exception as e:
                # 如果模型预测失败，使用启发式评估
                print(f"模型预测错误: {e}")
                # 创建临时棋盘进行启发式评估
                temp_board = chess.Board(board_fen)
                value = self._heuristic_evaluate(temp_board)
                policy = np.zeros(4096)  # 空策略
            
            # 如果还有未尝试的移动，扩展一个节点
            if node.untried_moves:
                node = node.expand(policy)
                # 对于新扩展的节点，使用模型预测的价值
                if node:
                    node.backpropagate(-value)  # 注意价值翻转
            else:
                # 如果没有未尝试的移动，使用模型预测的价值
                node.backpropagate(-value)  # 注意价值翻转
        
        # 计算移动概率分布（基于访问次数）
        moves = []
        visit_counts = []
        for child in root.children:
            moves.append(child.move)
            visit_counts.append(child.visits)
        
        # 应用温度参数
        if temperature > 0 and visit_counts:
            # 应用温度参数调整访问次数
            visit_counts = np.array(visit_counts)
            visit_counts = visit_counts ** (1 / temperature)
        
        # 转换为概率分布
        if sum(visit_counts) > 0:
            move_probs = [v / sum(visit_counts) for v in visit_counts]
        else:
            move_probs = [1.0 / len(visit_counts)] * len(visit_counts) if visit_counts else []
        
        # 创建概率字典
        move_prob_dict = dict(zip(moves, move_probs))
        
        # 恢复原始游戏状态
        self.game.set_fen(current_fen)
        
        # 只返回概率分布，符合训练器期望
        return move_prob_dict
    
    def get_action(self, board_array=None, temperature=1.0):
        """
        获取AI的动作
        参数：
            board_array: 棋盘数组表示
            temperature: 温度参数
        返回：
            最佳移动
        """
        # 使用search方法获取概率分布
        move_probs = self.search(board_array=board_array, temperature=temperature)
        
        # 选择概率最大的移动
        if move_probs:
            return max(move_probs.items(), key=lambda x: x[1])[0]
        return None
    
    def search_with_time_limit(self, board_array=None, time_limit_ms=1000):
        """
        在给定时间限制内执行蒙特卡洛树搜索
        参数：
            board_array: 棋盘数组表示
            time_limit_ms: 时间限制（毫秒）
        返回：
            最佳移动
        """
        # 保存当前游戏状态
        current_fen = self.game.get_fen()
        
        # 创建根节点
        root = MCTSNode(self.game)
        
        # 记录开始时间
        start_time = time.time()
        simulations = 0
        time_limit = time_limit_ms / 1000.0  # 转换为秒
        
        # 在时间限制内执行尽可能多的模拟
        while time.time() - start_time < time_limit:
            node = root
            
            # 选择阶段
            while node.untried_moves == [] and node.children:
                node = node.select(self.c_puct)
            
            # 检查是否为终局状态
            if node.game.is_game_over():
                winner = node.game.get_winner()
                value = winner
                node.backpropagate(-value)
                simulations += 1
                continue
            
            # 扩展阶段
            board_fen, board_array = node.game.get_state()
            try:
                policy, value = self.model.predict(board_array)
            except Exception as e:
                print(f"模型预测错误: {e}")
                temp_board = chess.Board(board_fen)
                value = self._heuristic_evaluate(temp_board)
                policy = np.zeros(4096)
            
            # 如果还有未尝试的移动，扩展一个节点
            if node.untried_moves:
                node = node.expand(policy)
                if node:
                    node.backpropagate(-value)
            else:
                node.backpropagate(-value)
            
            simulations += 1
        
        print(f"在{time_limit_ms}毫秒内完成{simulations}次模拟")
        
        # 计算移动概率分布
        moves = []
        visit_counts = []
        for child in root.children:
            moves.append(child.move)
            visit_counts.append(child.visits)
        
        # 转换为概率分布
        if sum(visit_counts) > 0:
            move_probs = [v / sum(visit_counts) for v in visit_counts]
        else:
            move_probs = [1.0 / len(visit_counts)] * len(visit_counts) if visit_counts else []
        
        # 选择概率最大的移动
        if root.children:
            best_move = max(root.children, key=lambda x: x.visits).move
        else:
            best_move = None
        
        # 恢复原始游戏状态
        self.game.set_fen(current_fen)
        
        return best_move