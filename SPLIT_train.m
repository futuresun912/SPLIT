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
% With balance=true and flagRho='line', accepted objective values are
% nonincreasing. A failed restart retains the previous factors and increments
% STATS.rejections. A native stop on such a step has status 'stalled'.
% In balanced line search, set revive=false to disable the final check for
% zero view-topic blocks that could lower the objective if reactivated.
% Optional opts.initTheta (d-by-T) supplies a training-only coefficient
% matrix for D = [X{t,:}]/V, with the same transforms and targets. Its
% first K left singular vectors seed the balanced line-search solver.
% H is refitted, so this is a subspace start. STATS.initialization records
% 'warm', 'fallback' (degenerate seed), 'spectral' or 'random'.
% Optional opts.checkpoints lists strictly increasing iterations in 1:nIter.
% For a nonempty list, STATS.checkpoints and STATS.checkpointTheta contain
% the reached iterations and their coefficient matrices, including the
% final solution once. At requested, nonterminal iterations, the optional
% callback opts.stopFcn(theta,iter) must return a logical scalar. Returning
% true ends the fit immediately with STATS.status set to 'validation'.
% A three-argument callback also receives a struct containing the A, B and H
% factors of that checkpoint, including any zero-block reactivation.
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
checkpoints = [];
if isfield(opts,'checkpoints') && ~isempty(opts.checkpoints)
    cp = opts.checkpoints;
    if ~isnumeric(cp) || ~isreal(cp) || ~isvector(cp) || ...
            any(~isfinite(cp) | cp~=fix(cp) | cp<1 | cp>opts.nIter) || ...
            any(diff(double(cp))<=0)
        error('SPLIT:Checkpoints','Use strictly increasing integers in 1:nIter.');
    end
    checkpoints = full(double(cp(:).'));
    snapshots = cell(1,numel(checkpoints)+1);
end
saved = 0;
hasStop = isfield(opts,'stopFcn');
if hasStop && (isempty(checkpoints) || ~isa(opts.stopFcn,'function_handle'))
    error('SPLIT:StopFcn','stopFcn requires a function handle and nonempty checkpoints.');
end
validateattributes(K,{'numeric'},{'real','scalar','finite','positive','integer'});
validateattributes(opts.absTol,{'numeric'},{'real','scalar','finite','nonnegative'});
validateattributes([l1 l2 eta],{'numeric'},{'real','numel',3,'finite','positive'});
if ~ismember(p,[1 2]) || ~ismember(q,[1 2])
    error('SPLIT:Penalty','flagA and flagB must be binary.');
end
line = strcmp(opts.flagRho,'line');
warm = isfield(opts,'initTheta') && ~isempty(opts.initTheta);
if warm && ~(balanced && line)
    error('SPLIT:WarmMode','initTheta requires balance=true and flagRho=''line''.');
end
revive = balanced && line && (~isfield(opts,'revive') || opts.revive);
if line
    rho = 1;
elseif strcmp(opts.flagRho,'fix')
    if isfield(opts,'rho_A'), rho = opts.rho_A; else, rho = opts.rho; end
    validateattributes(rho,{'numeric'},{'real','scalar','finite','positive'});
else
    error('SPLIT:Step','flagRho must be line or fix.');
end

[T,V] = size(X);
if ~iscell(X) || ~ismatrix(X) || isempty(X) || ~iscell(Y) || numel(Y) ~= T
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
    Y{t} = double(Y{t});
    if t <= blocks
        % Convert before concatenation to avoid integer rounding of other views.
        views = cellfun(@double,X(t,:),'UniformOutput',false);
        D{t} = [views{:}]/V;
    elseif ~isequal(X(t,:),X(1,:))
        error('SPLIT:Shared','Shared designs must have identical rows in every task.');
    end
end
if shared, Y = {[Y{:}]}; end
R = eta*eye(K);
initialization = 'random';
if balanced
    if K > min(T,d)
        error('SPLIT:Rank','Spectral initialization requires K <= min(T,d).');
    end
    initialization = 'spectral';
    if warm
        seed = opts.initTheta;
        if ~isnumeric(seed) || ~isreal(seed) || ~isequal(size(seed),[d T]) || ...
                any(~isfinite(seed(:)))
            error('SPLIT:WarmShape','initTheta must be a finite real d-by-T matrix.');
        end
        initialization = 'fallback';
        seed = full(double(seed));
        [U,S,~] = svd(seed,'econ');
        % Avoid arbitrary null-space vectors, a fully masked view (e.g.
        % after strong L1 shrinkage) or a zero fitted prediction.
        if S(K,K) > max(d,T)*eps(S(1,1)) && ...
                all(accumarray(group(:),double(any(seed~=0,2)))>0) && ...
                all(sum(mass(U(:,1:K),group,V,2),2) > eps^2)
            [A,B] = factor(U(:,1:K),group,V,p,q,l1/l2);
            H = fitTopics(D,Y,A.*B(group,:),R,T);
            if any(H(:)), initialization = 'warm'; end
        end
    end
    if ~strcmp(initialization,'warm')
        C = crossProduct(D,Y,[],d,T);
        [U,~,~] = svd(full(C),'econ');
        [A,B] = factor(U(:,1:K),group,V,p,q,l1/l2);
        H = fitTopics(D,Y,A.*B(group,:),R,T);
    end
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
rejections = 0;
revivals = 0;
status = 'maxIter';
for iter = 1:opts.nIter
    rejected = false;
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
        value = objective(loss,An,Bn,Hn,p,q,l1,l2,eta);
        if ~isfinite(value)
            error('SPLIT:Objective','Non-finite objective. Check data, penalties and step.');
        end
        if ~balanced || ~line || iter == 1 || value <= Fval(iter-1)
            break
        end
        if attempt == 2
            % Even without momentum, roundoff near a stationary point can
            % increase the measured objective. Keep the accepted factors.
            An = A;
            Bn = B;
            Hn = H;
            value = Fval(iter-1);
            rejected = true;
            rejections = rejections+1;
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
        revived = false;
        if revive && any(B(:)==0)
            [A,B,H,next] = reviveBlock(D,Y,group,p,q,opts,A,B,H,value);
            if next < value
                Fval(iter) = next;
                Ahat = A;
                c = 1;
                revivals = revivals+1;
                restarts = restarts+1;
                revived = true;
            end
        end
        if ~revived
            status = 'converged';
            if rejected, status = 'stalled'; end
            break
        end
    end
    % Use accepted factors after any zero-block revival. A terminal fit
    % is recorded once below, including when the callback stops training.
    if saved<numel(checkpoints) && checkpoints(saved+1)==iter && iter<opts.nIter
        theta = (A.*B(group,:))*H;
        if hasStop
            if nargin(opts.stopFcn)==3
                stop = opts.stopFcn(theta,iter,struct('A',A,'B',B,'H',H));
            else
                stop = opts.stopFcn(theta,iter);
            end
            if ~islogical(stop) || ~isscalar(stop)
                error('SPLIT:StopFcn','stopFcn must return a logical scalar.');
            end
            if stop
                status = 'validation';
                break
            end
        end
        saved = saved+1;
        snapshots{saved} = theta;
    end
end
W = A.*B(group,:);
Ta = W*H;
STATS = struct('A',A,'B',B,'W',W,'H',H,'Fval',Fval(1:iter),'time',cputime-cpu, ...
    'wallTime',toc(wall),'iterations',iter,'status',status,'step',rho, ...
    'backtracks',backtracks,'restarts',restarts,'rejections',rejections, ...
    'revivals',revivals, ...
    'initialization',initialization);
if ~isempty(checkpoints)
    snapshots{saved+1} = Ta;
    STATS.checkpoints = [checkpoints(1:saved) double(iter)];
    STATS.checkpointTheta = snapshots(1:saved+1);
end
end

function value = objective(loss,A,B,H,p,q,l1,l2,eta)
value = loss + l1/p*sum(abs(A(:)).^p) + l2/q*sum(abs(B(:)).^q) ...
    + eta/2*sum(H(:).^2);
end

function [A,B,H,value] = reviveBlock(D,Y,group,p,q,opts,A,B,H,value)
% A zero B masks the loss gradient of A. At a stopping point try one
% block directly in W, along its negative loss gradient with H fixed.
l1 = opts.lambda1;
l2 = opts.lambda2;
eta = opts.eta;
W = A.*B(group,:);
G = crossProduct(D,Y,W*H,size(W,1),size(H,2))*H';
r = p*q/(p+q);
best = -1e-12*max(1,value);
topic = 0;
[views,topics] = find(B==0);
for i = 1:numel(views)
    rows = group==views(i);
    k = topics(i);
    g = norm(G(rows,k));
    if g == 0, continue; end
    u = -G(rows,k)/g;
    % After minimizing the factor penalties, moving to t*u costs
    % delta(t) = L*t^2/2 - g*t + penalty*t^r for t>0.
    penalty = (1/p+1/q)*l2^(p/(p+q))*(l1*sum(abs(u).^p))^(q/(p+q));
    if r == 1 && g <= penalty, continue; end
    direction = zeros(size(W,1),1);
    direction(rows) = u;
    L = projectedNorm(D,direction*H(k,:));
    if L <= 0 || ~isfinite(L), continue; end
    if r == 1
        t = (g-penalty)/L;
    else
        % Minimize delta(t)/t to detect descent even across the cusp at 0.
        t = (2*penalty*(1-r)/L)^(1/(2-r));
    end
    delta = L*t^2/2-g*t+penalty*t^r;
    if isfinite(delta) && delta < best
        best = delta;
        block = rows;
        topic = k;
        trial = t*u;
    end
end
if topic == 0, return; end
W(block,topic) = trial;
[An,Bn] = factor(W,group,size(B,1),p,q,l1/l2);
[Hn,loss] = fitTopics(D,Y,An.*Bn(group,:),eta*eye(size(H,1)),size(H,2));
[An,Bn,Hn] = rescale(An,Bn,Hn,p,q,l2,eta);
candidate = objective(loss,An,Bn,Hn,p,q,l1,l2,eta);
if isfinite(candidate) && candidate < value
    A = An;
    B = Bn;
    H = Hn;
    value = candidate;
end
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
