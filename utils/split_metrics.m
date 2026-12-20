function [auc,acc,detail] = split_metrics(Y,S,cut)
%SPLIT_METRICS Evaluate binary tasks with one column per task.
% Y contains -1 or +1, S contains raw scores, and cut is a scalar or
% one threshold per column (default 0). Scores equal to cut predict +1.
% Single-class tasks have undefined AUC and balanced accuracy. Omit them
% from those two means and return NaN when no task has both classes.
% F1 uses +1 as the positive class and is zero for an empty denominator.

if nargin < 3 || isempty(cut)
    cut = 0;
end
if ~isnumeric(Y) || ~isreal(Y) || ~ismatrix(Y) || isempty(Y) || ...
        any(Y(:) ~= 1 & Y(:) ~= -1)
    error('SPLIT:Labels','Y must be a nonempty matrix of -1 and +1 labels.');
end
if ~isnumeric(S) || ~isreal(S) || ~isequal(size(S),size(Y)) || any(~isfinite(S(:)))
    error('SPLIT:Scores','S must be a finite real score matrix the same size as Y.');
end
[n,T] = size(Y);
if ~isnumeric(cut) || ~isreal(cut) || any(~isfinite(cut(:))) || ...
        ~(isscalar(cut) || isequal(size(cut),[1,T]))
    error('SPLIT:Threshold','cut must be a finite scalar or a 1-by-T row vector.');
end

positive = Y > 0;
predicted = bsxfun(@ge,double(S),double(cut));
correct = predicted == positive;
p = sum(positive,1);
q = n-p;
valid = p > 0 & q > 0;
taskAUC = nan(1,T);
for t = 1:T
    if ~valid(t), continue; end
    % Each positive beats all negatives at lower scores and receives
    % half credit against negatives in its own group of tied scores.
    [s,order] = sort(full(S(:,t)));
    last = [find(s(2:end) ~= s(1:end-1)); n];
    cumulative = cumsum(positive(order,t));
    pos = diff([0;cumulative(last)]);
    neg = diff([0;last])-pos;
    taskAUC(t) = sum(pos.*(cumsum(neg)-0.5*neg))/(p(t)*q(t));
end
taskAccuracy = mean(correct,1);
acc = mean(taskAccuracy);
auc = NaN;
if any(valid)
    auc = mean(taskAUC(valid));
end
if nargout < 3
    return
end

tp = sum(positive & predicted,1);
tn = sum(~positive & ~predicted,1);
den = p + sum(predicted,1);
balanced = NaN;
if any(valid)
    balanced = mean((tp(valid)./p(valid) + tn(valid)./q(valid))/2);
end
detail.taskAUC = taskAUC;
detail.taskAccuracy = taskAccuracy;
detail.macroF1 = mean(2*tp./max(1,den));
detail.microF1 = 2*sum(tp)/max(1,sum(den));
detail.exactMatch = mean(all(correct,2));
detail.balancedAccuracy = balanced;
end
