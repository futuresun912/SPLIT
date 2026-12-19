function STATS = myReorder(STATS,para)

A = STATS.A;
B = STATS.B;
W = STATS.W;
H = STATS.H;
Bg = para.B;
numK = para.numK;
% Each learned topic may appear only once. A permutation preserves W*H.
similarity = B' * Bg;
order = zeros(1,numK);
for k = 1:numK
    [~,j] = max(similarity(:,k));
    order(k) = j;
    similarity(j,:) = -Inf;
end
    
STATS.A = A(:,order);
STATS.B = B(:,order);
STATS.W = W(:,order);
STATS.H = H(order,:);

end