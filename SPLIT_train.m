function [Ta,STATS] = SPLIT_train(X,Y,opts)
%SPLIT_TRAIN Fit the multiplicative multi-view multi-task model.
% X is T-by-V. Task t has a column target Y{t} and aligned view matrices
% X{t,v}. Sample counts can vary with t. Ta is features-by-tasks.
% Required options: lambda1, lambda2, eta, numK, flagA, flagB, flagRho,
% nIter and absTol. Use flagA=false for SPLIT1, true for SPLIT2, and
% flagB=true for both. 'fix' uses rho_A or rho. 'line' uses backtracking.
% Optional shared=true batches tasks with identical design matrices.
% Optional balance=true enables spectral initialization, penalty-minimizing
% rescaling and momentum restart. Default updates follow the 2019 release.
cpu = cputime;
wall = tic;
l1 = opts.lambda1;
l2 = opts.lambda2;
eta = opts.eta;
K = opts.numK;
p = 1 + double(opts.flagA);
q = 1 + double(opts.flagB);
shared = isfield(opts,'shared') && opts.shared;
balanced = isfield(opts,'balance') && opts.balance;
verbose = isfield(opts,'dbFlag') && opts.dbFlag;
validateattributes(opts.nIter,{'numeric'},{'real','scalar','finite','positive','integer'});
validateattributes(K,{'numeric'},{'real','scalar','finite','positive','integer'});
validateattributes(opts.absTol,{'numeric'},{'real','scalar','finite','nonnegative'});
validateattributes([l1 l2 eta],{'numeric'},{'real','numel',3,'finite','positive'});
if ~ismember(p,[1 2]) || ~ismember(q,[1 2])
    error('SPLIT:Penalty','flagA and flagB must be binary.');
end
line = strcmp(opts.flagRho,'line');
if line
    rho = 1;
elseif strcmp(opts.flagRho,'fix')
    if isfield(opts,'rho_A'), rho = opts.rho_A; else, rho = opts.rho; end
    validateattributes(rho,{'numeric'},{'real','scalar','finite','positive'});
else
    error('SPLIT:Step','flagRho must be line or fix.');
end

[T,V] = size(X);
if ~iscell(X) || isempty(X) || ~iscell(Y) || numel(Y) ~= T
    error('SPLIT:Data','Expected T-by-V views and one target vector per task.');
end
width = cellfun('size',X(1,:),2);
d = sum(width);
if any(~width) || any(any(bsxfun(@ne,cellfun('size',X,2),width)))
    error('SPLIT:Data','Each view needs a common nonzero width across tasks.');
end
group = repelem((1:V)',width(:));
% Store one design and target block per independent ridge solve.
blocks = T;
if shared, blocks = 1; end
D = cell(blocks,1);
for t = 1:T
    if ~iscolumn(Y{t}) || isempty(Y{t}) || any(cellfun('size',X(t,:),1) ~= numel(Y{t}))
        error('SPLIT:Data','Align each task with a nonempty column of targets.');
    end
    if t <= blocks
        D{t} = [X{t,:}]/V;
    elseif ~isequal(X(t,:),X(1,:))
        error('SPLIT:Shared','Shared designs must have identical rows in every task.');
    end
end
if shared, Y = {[Y{:}]}; end
R = eta*eye(K);
if balanced
    if K > min(T,d)
        error('SPLIT:Rank','Spectral initialization requires K <= min(T,d).');
    end
    C = crossProduct(D,Y,[],d,T);
    [U,~,~] = svd(full(C),'econ');
    [A,B] = factor(U(:,1:K),group,V,p,q,l1/l2);
    H = fitTopics(D,Y,A.*B(group,:),R,T);
    [A,B,H] = rescale(A,B,H,p,q,l2,eta);
else
    A = rand(d,K);
    B = ones(V,K);
    H = rand(K,T);
end

Fval = zeros(opts.nIter,1);
c = 1;
Ahat = A;
backtracks = 0;
restarts = 0;
status = 'maxIter';
for iter = 1:opts.nIter
    if balanced && line, rho = min(1,2*rho); end
    Bc = B(group,:);
    for attempt = 1:2
        C = crossProduct(D,Y,(Ahat.*Bc)*H,d,T);
        grad = (C*H').*Bc;
        if p == 2, grad = grad + l1*Ahat; end
        while true
            An = Ahat-rho*grad;
            if p == 1
                An = sign(An).*max(0,abs(An)-rho*l1);
            end
            if ~line, break; end
            % Exact quadratic remainder of the smooth loss. No subtraction
            % of nearly equal objectives or repeated loss at Ahat.
            change = An-Ahat;
            size2 = sum(change(:).^2);
            curvature = projectedNorm(D,(change.*Bc)*H);
            if p == 2, curvature = curvature+l1*size2; end
            if rho*curvature <= size2, break; end
            rho = rho/2;
            backtracks = backtracks+1;
            if rho == 0 || ~isfinite(size2)
                error('SPLIT:Step','Backtracking failed. Check inputs and scaling.');
            end
        end
        if balanced
            [An,Bn] = factor(An.*Bc,group,V,p,q,l1/l2);
        else
            Bn = ((l1/l2)*mass(An,group,V,p)).^(1/q);
        end
        [Hn,loss] = fitTopics(D,Y,An.*Bn(group,:),R,T);
        if balanced, [An,Bn,Hn] = rescale(An,Bn,Hn,p,q,l2,eta); end
        value = loss + l1/p*sum(abs(An(:)).^p) + l2/q*sum(abs(Bn(:)).^q) ...
            + eta/2*sum(Hn(:).^2);
        if ~isfinite(value)
            error('SPLIT:Objective','Non-finite objective. Check data, penalties and step.');
        end
        if ~balanced || ~line || iter == 1 || attempt == 2 || ...
                value <= Fval(iter-1)+1e-12*max(1,Fval(iter-1))
            break
        end
        % Retry without extrapolation, keeping the last accepted factors.
        Ahat = A;
        c = 1;
        restarts = restarts+1;
    end
    cn = (1+sqrt(1+4*c^2))/2;
    Ahat = An+(c-1)/cn*(An-A);
    c = cn;
    A = An;
    B = Bn;
    H = Hn;
    Fval(iter) = value;
    if verbose, fprintf('SPLIT %d objective %.12g step %.4g\n',iter,value,rho); end
    if iter>1 && abs(value-Fval(iter-1)) < opts.absTol*max(eps,Fval(iter-1))
        status = 'converged';
        break
    end
end
W = A.*B(group,:);
Ta = W*H;
STATS = struct('A',A,'B',B,'W',W,'H',H,'Fval',Fval(1:iter),'time',cputime-cpu, ...
    'wallTime',toc(wall),'iterations',iter,'status',status,'step',rho, ...
    'backtracks',backtracks,'restarts',restarts);
end

function C = crossProduct(D,Y,theta,d,T)
if numel(D) == 1
    if isempty(theta), C = D{1}'*Y{1}; else, C = D{1}'*(D{1}*theta-Y{1}); end
else
    C = zeros(d,T);
    for t = 1:T
        if isempty(theta)
            C(:,t) = D{t}'*Y{t};
        else
            C(:,t) = D{t}'*(D{t}*theta(:,t)-Y{t});
        end
    end
end
end

function s = projectedNorm(D,delta)
if numel(D) == 1
    r = D{1}*delta;
    s = sum(r(:).^2);
else
    s = 0;
    for t = 1:numel(D)
        s = s + sum((D{t}*delta(:,t)).^2);
    end
end
end

function [H,loss] = fitTopics(D,Y,W,R,T)
% Reuse each projection for the ridge solve and residual.
H = zeros(size(W,2),T);
loss = 0;
for t = 1:numel(D)
    Z = D{t}*W;
    h = (Z'*Z+R)\(Z'*Y{t});
    if numel(D) == 1, H = h; else, H(:,t) = h; end
    if nargout > 1
        r = Z*h-Y{t};
        loss = loss+sum(r(:).^2)/2;
    end
end
end

function M = mass(A,group,V,p)
M = zeros(V,size(A,2));
for v = 1:V
    a = A(group==v,:);
    if p == 1, M(v,:) = sum(abs(a),1); else, M(v,:) = sum(a.^2,1); end
end
end

function [A,B] = factor(W,group,V,p,q,ratio)
% Minimize the A,B penalties at fixed W. A zero block stays exactly zero.
B = (ratio*mass(W,group,V,p)).^(1/(p+q));
den = B(group,:);
den(den == 0) = 1;
A = W./den;
end

function [A,B,H] = rescale(A,B,H,p,q,l2,eta)
% Scale each topic against H at fixed W*H, preserving the A/B balance.
m = l2*sum(abs(B).^q,1);
u = eta*sum(H.^2,2).';
active = m>0 & u>0;
z = ones(size(m));
z(active) = (u(active)./m(active)).^(1/(2+p*q/(p+q)));
A = bsxfun(@times,A,z.^(q/(p+q)));
B = bsxfun(@times,B,z.^(p/(p+q)));
H = bsxfun(@rdivide,H,z.');
end
