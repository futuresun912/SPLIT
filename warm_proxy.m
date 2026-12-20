function [theta,stats] = warm_proxy(D,Y,kind)
%WARM_PROXY Obtain a training-only seed for aligned multiview tasks.
% D is the transformed training design [X{:}]/numel(X). Y contains
% one training target column per task, centered if the map requires it.
% 'ridge' solves the smaller primal or dual system. 'lasso' runs 32
% accelerated proximal steps. 'cold' returns [] for the default start.
% Both penalties use half the sum of squared residuals as their loss.
if ~any(strcmp(kind,{'ridge','lasso','cold'}))
    error('warm_proxy:Kind','Choose ridge, lasso or cold.');
end
stats = struct('kind',kind,'lambda',0,'alpha',0,'iterations',0, ...
    'step',0,'backtracks',0);
if strcmp(kind,'cold')
    theta = [];
    return
end
if ~isnumeric(D) || ~ismatrix(D) || ~isreal(D) || isempty(D) || ...
        ~isnumeric(Y) || ~ismatrix(Y) || ~isreal(Y) || isempty(Y) || ...
        size(D,1)~=size(Y,1) || any(~isfinite(D(:))) || any(~isfinite(Y(:)))
    error('warm_proxy:Data','Supply finite real training matrices with matching rows.');
end
D = double(D);
Y = double(Y);
[n,d] = size(D);
theta = zeros(d,size(Y,2));
scale = full(sum(D(:).^2))/min(n,d);
if scale==0, return; end
if ~isfinite(scale) || ~isfinite(1/scale)
    error('warm_proxy:Scale','Rescale the design before computing a seed.');
end
if strcmp(kind,'ridge')
    stats.lambda = .1*scale;
    if d<=n
        theta = (D'*D+stats.lambda*eye(d))\(D'*Y);
    else
        theta = D'*((D*D'+stats.lambda*eye(n))\Y);
    end
    return
end

% Shared elementwise L1 penalty and a common line search for all tasks.
C = D'*Y;
stats.alpha = .03*full(max(abs(C(:))));
step = 1/scale;
Z = theta;
t = 1;
for i = 1:32
    gradient = D'*(D*Z-Y);
    while true
        next = Z-step*gradient;
        next = sign(next).*max(0,abs(next)-step*stats.alpha);
        delta = next-Z;
        product = D*delta;
        curvature = sum(product(:).^2);
        movement = sum(delta(:).^2);
        if ~isfinite(curvature) || ~isfinite(movement)
            error('warm_proxy:Scale','Nonfinite step. Check input scaling.');
        end
        if step*curvature<=movement, break; end
        step = step/2;
        stats.backtracks = stats.backtracks+1;
        if step==0, error('warm_proxy:Step','Lasso backtracking failed.'); end
    end
    tNext = (1+sqrt(1+4*t*t))/2;
    Z = next+((t-1)/tNext)*(next-theta);
    theta = next;
    t = tNext;
end
stats.iterations = i;
stats.step = step;
end
