import chess
import numpy as np

class ChessGame:
    """
    象棋游戏核心类，处理棋盘表示、规则和游戏状态
    """
    def __init__(self):
        # 使用python-chess库初始化棋盘
        self.board = chess.Board()
        # 记录游戏历史
        self.move_history = []
    
    def reset(self):
        """重置游戏到初始状态"""
        self.board.reset()
        self.move_history = []
        return self.get_state()
    
    def get_state(self):
        """获取当前棋盘状态的表示
        返回：
            board_fen: FEN字符串表示
            board_array: 8x8x12的numpy数组表示
        """
        # 返回FEN字符串
        board_fen = self.board.fen()
        
        # 创建棋盘的数值表示
        board_array = self._board_to_array()
        
        return board_fen, board_array
    
    def _board_to_array(self):
        """将棋盘转换为数值数组表示
        8x8的棋盘，每个位置有12个通道（6种棋子类型，每种有黑白两方）
        """
        # 初始化8x8x12的数组
        board_array = np.zeros((8, 8, 12), dtype=np.float32)
        
        # 定义棋子类型到索引的映射
        piece_to_channel = {
            'P': 0,  # 白兵
            'N': 1,  # 白马
            'B': 2,  # 白象
            'R': 3,  # 白车
            'Q': 4,  # 白后
            'K': 5,  # 白王
            'p': 6,  # 黑兵
            'n': 7,  # 黑马
            'b': 8,  # 黑象
            'r': 9,  # 黑车
            'q': 10, # 黑后
            'k': 11  # 黑王
        }
        
        # 填充数组
        for square, piece in self.board.piece_map().items():
            # 计算行列位置
            row = 7 - (square // 8)
            col = square % 8
            # 获取棋子类型对应的通道索引
            piece_type = piece.symbol()
            channel = piece_to_channel[piece_type]
            # 在对应位置设置为1
            board_array[row, col, channel] = 1
        
        return board_array
    
    def make_move(self, move):
        """执行一步棋
        参数：
            move: 字符串格式的移动（如'e2e4'）或chess.Move对象
        返回：
            success: 移动是否成功
            reward: 移动的奖励
            done: 游戏是否结束
        """
        try:
            # 如果是字符串，转换为Move对象
            if isinstance(move, str):
                move_obj = chess.Move.from_uci(move)
                # 验证移动是否合法
                if move_obj not in self.board.legal_moves:
                    return False, -1, False
            else:
                move_obj = move
            
            # 记录移动前的状态，用于检查是否有吃子
            captured_piece = self.board.piece_at(move_obj.to_square)
            
            # 执行移动
            self.board.push(move_obj)
            self.move_history.append(move_obj)
            
            # 计算奖励
            reward = 0
            if captured_piece:
                # 吃子奖励
                piece_values = {
                    chess.PAWN: 1,
                    chess.KNIGHT: 3,
                    chess.BISHOP: 3,
                    chess.ROOK: 5,
                    chess.QUEEN: 9,
                    chess.KING: 0
                }
                reward += piece_values[captured_piece.piece_type]
            
            # 检查游戏是否结束
            done = self.board.is_game_over()
            if done:
                if self.board.is_checkmate():
                    # 胜利奖励
                    if self.board.turn == chess.BLACK:  # 如果当前回合是黑方，说明白方赢了
                        reward += 100 if self.move_history[-1].color == chess.WHITE else -100
                    else:
                        reward += 100 if self.move_history[-1].color == chess.BLACK else -100
                elif self.board.is_stalemate() or self.board.is_insufficient_material():
                    # 和棋奖励
                    reward += 0
            
            return True, reward, done
        except Exception as e:
            print(f"移动错误: {e}")
            return False, -1, False
    
    def get_legal_moves(self):
        """获取当前所有合法移动
        返回：
            legal_moves: 合法移动的列表
        """
        return list(self.board.legal_moves)
    
    def get_legal_moves_uci(self):
        """获取当前所有合法移动的UCI字符串表示
        返回：
            legal_moves_uci: 合法移动的UCI字符串列表
        """
        return [move.uci() for move in self.board.legal_moves]
    
    def is_game_over(self):
        """检查游戏是否结束"""
        return self.board.is_game_over()
    
    def get_winner(self):
        """获取游戏胜利者
        返回：
            1: 白方胜利
            -1: 黑方胜利
            0: 和棋或游戏未结束
        """
        if not self.is_game_over():
            return 0
        
        if self.board.is_checkmate():
            # 检查谁是将杀方
            if self.board.turn == chess.BLACK:  # 如果当前回合是黑方，说明白方赢了
                return 1
            else:
                return -1
        else:
            # 和棋情况
            return 0
    
    def get_turn(self):
        """获取当前回合
        返回：
            chess.WHITE 或 chess.BLACK
        """
        return self.board.turn
    
    def get_fen(self):
        """获取当前棋盘的FEN表示"""
        return self.board.fen()
    
    def set_fen(self, fen):
        """设置棋盘为指定的FEN状态
        参数：
            fen: FEN字符串
        返回：
            success: 设置是否成功
        """
        try:
            self.board.set_fen(fen)
            return True
        except Exception as e:
            print(f"设置FEN错误: {e}")
            return False
    
    def undo_move(self):
        """撤销上一步棋
        返回：
            success: 撤销是否成功
        """
        if len(self.move_history) > 0:
            self.board.pop()
            self.move_history.pop()
            return True
        return False
    
    def get_board_representation(self):
        """获取棋盘的字符串表示"""
        return str(self.board)