function P = precision_k(score_mat,true_mat,K)
%PRECISION_K Mean precision at ranks 1 through K, one instance per column.
% Rows are labels, with positive targets > 0. Equal scores are ranked by
% ascending row index. Implicit sparse zeros are ordinary scores.
if ~isnumeric(score_mat) || ~isreal(score_mat) || ~ismatrix(score_mat) || ...
        isempty(score_mat) || any(isnan(score_mat(:)) | isinf(score_mat(:))) || ...
        ~(isnumeric(true_mat) || islogical(true_mat)) || ~isreal(true_mat) || ...
        ~isequal(size(score_mat),size(true_mat)) || ...
        any(isnan(true_mat(:)) | isinf(true_mat(:)))
    error('evaluation:Ranking','Expected equal-size finite real score and target matrices.');
end
if ~isnumeric(K) || ~isreal(K) || ~isscalar(K) || ~isfinite(K) || ...
        K ~= fix(K) || K < 1 || K > size(score_mat,1)
    error('evaluation:Rank','K must be an integer from 1 to the number of labels.');
end
K = double(K);
hits = zeros(K,1);
for i = 1:size(score_mat,2)
    [~,order] = sort(full(score_mat(:,i)),'descend');
    hits = hits + (true_mat(order(1:K),i) > 0);
end
P = cumsum(hits)./(1:K)'/size(score_mat,2);
end
