function [Ypre,Yout] = SPLIT_test(X,Ta,opts)
%SPLIT_TEST Predict from a task-by-view cell array and fitted weights.
% Supply the same transformed views, in training order, for each task.
% Yout holds raw scores. Ypre holds +/-1 labels when opts.flagRC is true,
% with zero assigned to +1. For regression Ypre equals Yout.
[T,V] = size(X);
if ~iscell(X) || ~ismatrix(X) || isempty(X) || size(Ta,2) ~= T
    error('SPLIT:Data','Supply one row of views per column of fitted weights.');
end
width = cellfun('size',X(1,:),2);
if sum(width) ~= size(Ta,1) || any(any(bsxfun(@ne,cellfun('size',X,2),width)))
    error('SPLIT:Width','Check view widths against the fitted weights.');
end
Ypre = cell(T,1);
Yout = cell(T,1);
for t = 1:T
    views = cellfun(@double,X(t,:),'UniformOutput',false);
    Yout{t} = ([views{:}]*Ta(:,t))/V;
    if opts.flagRC
        Ypre{t} = 2*(Yout{t}>=0)-1;
    else
        Ypre{t} = Yout{t};
    end
end
end
